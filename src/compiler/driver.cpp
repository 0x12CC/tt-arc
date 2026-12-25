#include "tool_support.hpp"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Driver/Compilation.h"
#include "clang/Driver/Driver.h"
#include "clang/Driver/Job.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"

using namespace llvm;
using namespace arc::compiler;
namespace blackhole = arc::detail::blackhole;

namespace {

namespace FS = std::filesystem;
namespace Opt = clang::options;

static void Add(Arguments &Args, std::initializer_list<std::string> Values) {
  append_range(Args, Values);
}

class Invocation {
  clang::DiagnosticOptions DiagnosticOptions;
  IntrusiveRefCntPtr<clang::DiagnosticIDs> Ids{new clang::DiagnosticIDs};
  clang::DiagnosticsEngine Diagnostics{Ids, DiagnosticOptions,
                                       new clang::TextDiagnosticPrinter(errs(), DiagnosticOptions)};
  Arguments Storage;
  BumpPtrAllocator Allocator;
  StringSaver Saver{Allocator};
  const Configuration &Config;

  void WrapLink(clang::driver::Command &Command) {
    Arguments Args{"--arc-link=" + Compilation->getDefaultToolChain().getTriple().str()};
    if (Config.SaveTemps)
      Args.emplace_back("--arc-save-temps");
    if (Config.Verbose)
      Args.emplace_back("--arc-verbose");
    Args.emplace_back(Command.getExecutable());
    opt::ArgStringList Wrapped;
    for (const std::string &Arg : Args)
      Wrapped.push_back(Saver.save(Arg).data());
    append_range(Wrapped, Command.getArguments());
    Command.replaceExecutable(Saver.save(Config.Self).data());
    Command.replaceArguments(std::move(Wrapped));
  }

public:
  clang::driver::Driver Driver;
  std::unique_ptr<clang::driver::Compilation> Compilation;

  Invocation(const Configuration &Config, const Arguments &Args)
      : Storage{Config.Clang, "--driver-mode=g++"}, Config(Config),
        Driver(Config.Clang, sys::getDefaultTargetTriple(), Diagnostics) {
    append_range(Storage, Args);
    if (!Config.HostOnly)
      Storage.emplace_back("-I" + Config.Include);
    auto Pointers =
        to_vector(map_range(Storage, [](const std::string &Arg) { return Arg.c_str(); }));
    Compilation.reset(Driver.BuildCompilation(Pointers));
  }

  bool Valid() const { return Compilation && !Diagnostics.hasErrorOccurred(); }

  void Extend(clang::driver::Command &Command, const Arguments &Args) {
    auto Updated = Command.getArguments();
    for (const std::string &Arg : Args)
      Updated.push_back(Saver.save(Arg).data());
    Command.replaceArguments(std::move(Updated));
  }

  void SetSource(clang::driver::Command &Command, StringRef Input, StringRef Source) {
    auto Updated = Command.getArguments();
    for (const char *&Arg : Updated)
      if (Arg == Input)
        Arg = Saver.save(Source).data();
    Command.replaceArguments(std::move(Updated));
  }

  int Execute() {
    if (!Valid())
      return Diagnostics.hasErrorOccurred() ? 1 : 0;
    if (!Config.HostOnly)
      for (auto &Command : Compilation->getJobs())
        if (Command.getSource().getKind() == clang::driver::Action::LinkJobClass)
          WrapLink(Command);
    SmallVector<std::pair<int, const clang::driver::Command *>> Failures;
    int Status = Driver.ExecuteCompilation(*Compilation, Failures);
    if (!Failures.empty())
      Status = Failures.front().first;
    return Status < 0 ? 1 : Status;
  }
};

static void RunClang(const Configuration &Config, const Arguments &Args) {
  if (int Status = Invocation(Config, Args).Execute())
    throw Status;
}

static void Append(Arguments &Dest, const opt::Arg &Arg, const opt::ArgList &Args) {
  opt::ArgStringList Rendered;
  Arg.render(Args, Rendered);
  append_range(Dest, Rendered);
}

static Arguments DeviceArguments(const opt::ArgList &Args) {
  Arguments Result;
  for (const opt::Arg *Arg : Args) {
    if (Arg->getOption().hasFlag(Opt::LinkerInput) || Arg->getOption().hasFlag(Opt::LinkOption))
      continue;
    StringRef Spelling = Arg->getSpelling();
    if (is_contained({"-D", "-U", "-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros",
                      "-std=", "-fno-rtti", "-frtti", "-fno-exceptions", "-fexceptions",
                      "-funsigned-char", "-fsigned-char", "-fshort-enums", "-ffast-math",
                      "-fno-fast-math", "-v"},
                     Spelling) ||
        Spelling.starts_with("-W") || Spelling.starts_with("-pedantic"))
      Append(Result, *Arg, Args);
  }
  if (!Args.hasArg(Opt::OPT_std_EQ))
    Result.emplace_back("-std=c++23");
  return Result;
}

static StringRef JobArgument(const clang::driver::Command &Command, StringRef Name) {
  const auto &Args = Command.getArguments();
  auto Found = find(Args, Name);
  return Found != Args.end() && ++Found != Args.end() ? *Found : "";
}

using Dependencies = std::vector<std::pair<FS::path, FS::path>>;

static void AddDeviceDependencies(Arguments &Command, const opt::ArgList &Args,
                                  const clang::driver::Command &Host, const FS::path &DeviceDeps,
                                  Dependencies &Deps) {
  StringRef Depfile = JobArgument(Host, "-dependency-file");
  if (Depfile.empty())
    return;
  Add(Command, {Args.hasArg(Opt::OPT_MD) ? "-MD" : "-MMD", "-MF", DeviceDeps.string()});
  if (Args.hasArg(Opt::OPT_MP))
    Command.emplace_back("-MP");
  const auto &HostArgs = Host.getArguments();
  for (size_t Index = 0; Index < HostArgs.size(); ++Index)
    if (StringRef(HostArgs[Index]) == "-MT" && Index + 1 < HostArgs.size())
      Add(Command, {"-MT", HostArgs[++Index]});
  Deps.emplace_back(Depfile.str(), DeviceDeps);
}

static void MergeDependencies(const Dependencies &Deps) {
  for (const auto &[Host, Device] : Deps)
    *OpenOutput(Host, sys::fs::OF_Append) << '\n' << ReadFile(Device)->getBuffer();
}

static FS::path GetArtifactOutput(const opt::ArgList &Args, const clang::driver::Command &Command) {
  StringRef Output = Args.getLastArgValue(Opt::OPT_o);
  if (!Output.empty())
    return Output.str();
  return Args.hasArg(Opt::OPT_c, Opt::OPT_S) ? Command.getOutputFilenames().front() : "a.out";
}

struct CompiledPass {
  const blackhole::device_pass *Pass;
  std::unique_ptr<MemoryBuffer> Bitcode;
  std::string Catalogue;
  json::Object Parsed;
};

static CompiledPass ReadPass(const blackhole::device_pass &Pass, const FS::path &Path) {
  CompiledPass Result{&Pass, ReadFile(Path)};
  LLVMContext Ctx;
  Result.Catalogue = ReadCatalogue(*ReadModule(Result.Bitcode->getMemBufferRef(), Ctx));
  Result.Parsed = ParseCatalogue(Result.Catalogue);
  return Result;
}

static bool HasDeviceCode(const CompiledPass &Compiled) {
  return Compiled.Parsed.getBoolean("has_device_code") == true;
}

// Returns the KernelName of a kernel ID, which ends in the mangled
// arc::detail::kernel_identity<KernelName>, without its scope.
static std::string KernelName(const json::Value &Kernel) {
  auto Id = Kernel.getAsObject()->getString("kernel_id");
  std::string Demangled = demangle(Id ? Id->split(':').second : StringRef());
  StringRef Name(Demangled);
  if (!Name.consume_front("arc::detail::kernel_identity<") || !Name.consume_back(">"))
    return Demangled;
  auto Scope = Name.rfind("::");
  return (Scope == StringRef::npos ? Name : Name.drop_front(Scope + 2)).str();
}

static const json::Value *FindKernel(const json::Array &Kernels, const json::Value &Kernel) {
  auto Id = Kernel.getAsObject()->getString("kernel_id");
  auto Found = find_if(Kernels, [&](const json::Value &Candidate) {
    return Candidate.getAsObject()->getString("kernel_id") == Id;
  });
  return Found == Kernels.end() ? nullptr : &*Found;
}

// A compute kernel's captures are its arguments, and the host packs one set
// for all three TRISCs. Code under a TRISC's macro can name a variable that the
// other TRISCs do not, which changes the closure on that TRISC only.
static void CheckTriscCaptures(const CompiledPass &First, const CompiledPass &Other) {
  const auto &Kernels = *First.Parsed.getArray("kernels");
  const auto &Others = *Other.Parsed.getArray("kernels");
  const auto Missing = [](const json::Value &Kernel, const CompiledPass &Pass) {
    return std::runtime_error("compute kernel " + KernelName(Kernel) + " is missing from the " +
                              Pass.Pass->name + " pass. Call create_kernel for it in every " +
                              "TRISC pass");
  };
  for (const json::Value &Kernel : Kernels) {
    const json::Value *Match = FindKernel(Others, Kernel);
    if (!Match)
      throw Missing(Kernel, Other);
    if (*Match != Kernel)
      throw std::runtime_error(
          "compute kernel " + KernelName(Kernel) + " captures different variables on " +
          First.Pass->name + " and " + Other.Pass->name +
          ". Name each captured variable on every TRISC, for example with " +
          "`if (arc::current_trisc == ...)` instead of #ifdef or if constexpr");
  }
  for (const json::Value &Kernel : Others)
    if (!FindKernel(Kernels, Kernel))
      throw Missing(Kernel, First);
}

// Packages every pass's bitcode as one offload binary, one entry per pass, and
// writes the catalogue that the host pass checks its packers against.
static Arguments PackageDevice(const Configuration &Config, const FS::path &Directory,
                               std::vector<CompiledPass> &Passes) {
  json::Array Kernels;
  const std::string Version = OffloadVersion(); // StringData holds references to it
  std::vector<object::OffloadBinary::OffloadingImage> Images;
  // Every TRISC pass, even one that found no kernels, must match the first.
  const CompiledPass *FirstTrisc = nullptr;
  for (auto &Compiled : Passes) {
    if (Compiled.Pass->kind == blackhole::kernel_compute) {
      if (FirstTrisc) {
        CheckTriscCaptures(*FirstTrisc, Compiled);
        continue;
      }
      FirstTrisc = &Compiled;
    }
    for (const json::Value &Kernel : *Compiled.Parsed.getArray("kernels"))
      Kernels.push_back(Kernel);
  }
  for (auto &Compiled : Passes) {
    if (!HasDeviceCode(Compiled))
      continue;
    object::OffloadBinary::OffloadingImage Image;
    Image.TheImageKind = object::IMG_Bitcode;
    Image.TheOffloadKind = object::OFK_None;
    Image.StringData["arc.version"] = Version;
    Image.StringData["pass"] = Compiled.Pass->name;
    Image.StringData["manifest"] = Compiled.Catalogue;
    Image.Image = std::move(Compiled.Bitcode);
    Images.push_back(std::move(Image));
  }
  if (Images.empty())
    return {};
  std::string Manifest;
  raw_string_ostream(Manifest) << json::Value(json::Object{{"format", blackhole::catalogue_format},
                                                           {"profile", blackhole::profile},
                                                           {"has_device_code", true},
                                                           {"kernels", std::move(Kernels)}});
  *OpenOutput(Directory / "manifest.json") << Manifest;
  *OpenOutput(Directory / "device.offload") << object::OffloadBinary::write(Images);
  return {"-DARC_DEVICE_MANIFEST_PATH=\"" + (Directory / "manifest.json").string() + "\"",
          "-fpass-plugin=" + Config.Plugin,
          "-fembed-offload-object=" + (Directory / "device.offload").string()};
}

static void CompilePass(const Configuration &Config, const opt::ArgList &Args,
                        const clang::driver::Command &Host, const FS::path &Source,
                        const FS::path &Directory, const blackhole::device_pass &Pass,
                        Dependencies &Deps) {
  auto Command = DeviceArguments(Args);
  append_range(Command, DeviceTarget());
  Add(Command, {"-nostdinc++", "--sysroot=" + Config.Sysroot, "-isystem" + Config.Cxx,
                "-isystem" + Config.CxxConfig, "-isystem" + Config.Sysroot + "/include",
                "-DARC_COMPILING_DEVICE", "-D" + std::string(Pass.macro)});
  if (Pass.kind == blackhole::kernel_compute)
    Command.emplace_back("-DARC_COMPILING_COMPUTE");
  Add(Command, {"-fpass-plugin=" + Config.Plugin, "-O0", "-Xclang", "-disable-O0-optnone", "-c",
                "-emit-llvm", "-x", "c++", Source.string(), "-o",
                (Directory / (std::string(Pass.name) + ".bc")).string()});
  AddDeviceDependencies(Command, Args, Host, Directory / (std::string(Pass.name) + ".d"), Deps);
  if (Args.hasArg(Opt::OPT__HASH_HASH_HASH))
    Command.emplace_back("-###");
  RunClang(Config, Command);
}

static Arguments PrepareDevice(const Configuration &Config, const opt::ArgList &Args,
                               const clang::driver::Command &Host, const FS::path &Source,
                               const FS::path &Directory, Dependencies &Deps) {
  if (Config.Sysroot.empty() || !FS::is_directory(Config.Cxx) ||
      !FS::is_directory(Config.CxxConfig) || !FS::is_regular_file(Config.Plugin))
    throw std::runtime_error("ARC device resources are unavailable; use --arc-host-only");
  FS::create_directories(Directory);
  const auto Bitcode = [&](const blackhole::device_pass &Pass) {
    return Directory / (std::string(Pass.name) + ".bc");
  };
  CompilePass(Config, Args, Host, Source, Directory, blackhole::data_movement_pass, Deps);
  if (Args.hasArg(Opt::OPT__HASH_HASH_HASH))
    return {};
  std::vector<CompiledPass> Passes;
  Passes.push_back(ReadPass(blackhole::data_movement_pass, Bitcode(blackhole::data_movement_pass)));
  if (Passes.front().Parsed.getBoolean("has_compute_kernels") == true) {
    for (const auto &Pass : blackhole::trisc_passes) {
      CompilePass(Config, Args, Host, Source, Directory, Pass, Deps);
      Passes.push_back(ReadPass(Pass, Bitcode(Pass)));
    }
  }
  return PackageDevice(Config, Directory, Passes);
}

static int Run(const Configuration &Config, const Arguments &Original) {
  Invocation Plan(Config, Original);
  if (!Plan.Valid() || Config.HostOnly)
    return Plan.Execute();
  const auto &Args = Plan.Compilation->getInputArgs();
  bool DryRun = Args.hasArg(Opt::OPT__HASH_HASH_HASH);
  bool Native = Args.hasArg(Opt::OPT_E, Opt::OPT_M, Opt::OPT_MM, Opt::OPT_fsyntax_only) ||
                Args.hasArg(Opt::OPT_fdriver_only);
  std::unique_ptr<TemporaryDirectory> Temp;
  unsigned SourceIndex = 0;
  Dependencies Deps;
  for (auto &Command : Plan.Compilation->getJobs())
    for (const auto &Input : Command.getInputInfos()) {
      if (!Input.isFilename() || Input.getType() != clang::driver::types::TY_CXX ||
          !FS::is_regular_file(Input.getFilename()))
        continue;
      if (!Args.hasArg(Opt::OPT_std_EQ))
        Plan.Extend(Command, {"-std=c++23"});
      if (Native)
        continue;
      auto Source = FS::absolute(Input.getFilename()).lexically_normal().string();
      Plan.SetSource(Command, Input.getFilename(), Source);
      if (!Temp)
        Temp = std::make_unique<TemporaryDirectory>(GetArtifactOutput(Args, Command), "arc",
                                                    Config.SaveTemps && !DryRun);
      FS::path Directory = Temp->Path / ("source-" + std::to_string(SourceIndex++));
      auto DeviceArgs = PrepareDevice(Config, Args, Command, Source, Directory, Deps);
      Plan.Extend(Command, DeviceArgs);
    }
  int Status = Plan.Execute();
  if (!Status && !DryRun)
    MergeDependencies(Deps);
  return Status;
}

static Arguments ParseArguments(Configuration &Config, ArrayRef<const char *> Input) {
  const std::pair<StringRef, bool Configuration::*> Flags[] = {
      {"--arc-host-only", &Configuration::HostOnly},
      {"--arc-save-temps", &Configuration::SaveTemps},
      {"--arc-verbose", &Configuration::Verbose}};
  const std::pair<StringRef, std::string Configuration::*> Values[] = {
      {"--arc-plugin=", &Configuration::Plugin},
      {"--arc-include=", &Configuration::Include},
      {"--arc-device-sysroot=", &Configuration::Sysroot},
      {"--arc-device-cxx-include=", &Configuration::Cxx},
      {"--arc-device-cxx-config=", &Configuration::CxxConfig},
      {"--arc-link=", &Configuration::HostTriple}};
  Arguments Args;
  for (const char *Value : Input) {
    StringRef Arg(Value);
    auto Flag = find_if(Flags, [&](const auto &Option) { return Arg == Option.first; });
    auto Setting =
        find_if(Values, [&](const auto &Option) { return Arg.starts_with(Option.first); });
    if (Flag != std::end(Flags))
      Config.*Flag->second = true;
    else if (Setting != std::end(Values))
      Config.*Setting->second = Arg.drop_front(Setting->first.size()).str();
    else if (Arg.starts_with("--arc-"))
      Fail("Unknown ARC option: " + Arg);
    else {
      Config.SaveTemps |= Arg == "-save-temps" || Arg.starts_with("-save-temps=");
      Config.Verbose |= Arg == "-v";
      Args.emplace_back(Value);
    }
  }
  if (!Config.HostOnly)
    erase_if(Args,
             [](StringRef Arg) { return Arg == "-save-temps" || Arg.starts_with("-save-temps="); });
  return Args;
}

} // namespace

int main(int Argc, char **Argv) {
  InitLLVM Initialization(Argc, Argv);
  return RunTool("arc++", [&] {
    BumpPtrAllocator Allocator;
    StringSaver Saver(Allocator);
    SmallVector<const char *> Expanded(Argv, Argv + Argc);
    if (!cl::ExpandResponseFiles(Saver, cl::TokenizeGNUCommandLine, Expanded))
      return 1;
    Configuration Config;
    Config.Self = sys::fs::getMainExecutable(Argv[0], reinterpret_cast<void *>(&main));
    Config.Plugin = (FS::path(Config.Self).parent_path() / ARC_PLUGIN_FILENAME).string();
    auto Args = ParseArguments(Config, ArrayRef(Expanded).drop_front());
    if (!Config.HostTriple.empty())
      return Link(Config, Args);
    if (!Args.empty() && (Args.front() == "-cc1" || Args.front() == "-cc1as")) {
      Args.insert(Args.begin(), Config.Clang);
      return Execute(Args);
    }
    return Run(Config, Args);
  });
}
