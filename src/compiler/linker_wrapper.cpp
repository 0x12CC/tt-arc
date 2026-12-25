#include "tool_support.hpp"

#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/Internalize.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;
using namespace arc::compiler;

namespace {

namespace FS = std::filesystem;

using Images = SmallVector<object::OffloadFile>;
using KernelMap = std::map<std::string, json::Value>;

namespace blackhole = arc::detail::blackhole;

using Processor = blackhole::processor_layout;

static void Run(const Arguments &Args, bool Verbose) {
  if (int Status = Execute(Args, Verbose))
    throw Status;
}

static void RunDeviceClang(const Configuration &Config, const Arguments &Args) {
  Arguments Command{Config.Clang};
  append_range(Command, DeviceTarget());
  append_range(Command, Args);
  Run(Command, Config.Verbose);
}

static void WriteBitcode(const Module &Device, const FS::path &Path) {
  WriteBitcodeToFile(Device, *OpenOutput(Path));
}

static void DefineGlobal(Module &Device, StringRef Name, Constant *Initializer) {
  auto *Previous = Device.getNamedGlobal(Name);
  if (Previous && Previous->hasInitializer())
    Fail("Duplicate reserved ARC device global: " + Name.str());
  if (Previous)
    Previous->setName(Name + ".declaration");
  auto *Global = new GlobalVariable(Device, Initializer->getType(), true,
                                    GlobalValue::ExternalLinkage, Initializer, Name);
  if (Previous) {
    Previous->replaceAllUsesWith(Global);
    Previous->eraseFromParent();
  }
}

// Returns the link's input files and sets Output. Device code in a library
// named with -l is not linked.
static Arguments FindInputs(ArrayRef<std::string> Args, FS::path &Output) {
  Arguments Inputs;
  for (size_t Index = 0; Index < Args.size(); ++Index) {
    StringRef Arg(Args[Index]);
    if ((Arg == "-o" || Arg == "--output") && Index + 1 < Args.size())
      Output = Args[++Index];
    else if (Arg.consume_front("--output="))
      Output = Arg.str();
    else if (FS::is_regular_file(Args[Index]))
      Inputs.push_back(Args[Index]);
  }
  return Inputs;
}

static Images ExtractImages(const Arguments &Inputs) {
  const std::string Version = OffloadVersion();
  Images Result;
  for (const std::string &Path : Inputs) {
    auto Buffer = ReadFile(Path);
    auto Kind = identify_magic(Buffer->getBuffer());
    if (Kind == file_magic::elf_shared_object)
      continue;
    Images Extracted;
    if (auto Error = object::extractOffloadBinaries(*Buffer, Extracted))
      Fail(toString(std::move(Error)));
    if (!Extracted.empty() && Kind == file_magic::archive)
      Fail("ARC device archives are not supported yet; pass fat objects "
           "directly");
    for (auto &Image : Extracted) {
      const auto &Binary = *Image.getBinary();
      if (Binary.getString("arc.version") != Version)
        Fail("Unsupported offload package in host link");
      if (none_of(blackhole::processors, [&](const Processor &Target) {
            return Binary.getString("pass") == Target.pass->name;
          }))
        Fail("ARC offload package has an unknown device pass; rebuild it with this arc++");
      Result.push_back(std::move(Image));
    }
  }
  return Result;
}

static void CollectKernels(Module &Device, StringRef Manifest, blackhole::kernel_kind Expected,
                           KernelMap &Kernels) {
  if (ReadCatalogue(Device) != Manifest)
    Fail("Offload package and bitcode kernel catalogue disagree");
  json::Object Catalogue = ParseCatalogue(Manifest);
  for (const json::Value &Value : *Catalogue.getArray("kernels")) {
    const auto *Kernel = Value.getAsObject();
    auto Id = Kernel ? Kernel->getString("kernel_id") : std::nullopt;
    auto Entry = Kernel ? Kernel->getString("entry") : std::nullopt;
    auto Bytes = Kernel ? Kernel->getInteger("capture_bytes") : std::nullopt;
    auto Kind = Kernel ? Kernel->getInteger("kind") : std::nullopt;
    if (!Id || !Entry || !Bytes || *Bytes < 0 || *Bytes > blackhole::max_capture_bytes ||
        Kind != Expected || !Entry->starts_with("arc_kernel_") || !Device.getFunction(*Entry) ||
        Device.getFunction(*Entry)->isDeclaration())
      Fail("Invalid device kernel entry/schema");
    if (!Kernels.emplace(Id->str(), Value).second)
      Fail("Duplicate device kernel identity: " + Id->str());
  }
  Device.eraseNamedMetadata(Device.getNamedMetadata("arc.kernel.catalogue"));
}

static void MergeDevice(Module &Linked, const Images &Input, const blackhole::device_pass &Pass,
                        KernelMap &Kernels) {
  for (const auto &File : Input) {
    const auto &Image = *File.getBinary();
    if (Image.getString("pass") != Pass.name)
      continue;
    auto Device = ReadModule(MemoryBufferRef(Image.getImage(), "device"), Linked.getContext());
    if (Linked.getTargetTriple().str().empty()) {
      Linked.setTargetTriple(Device->getTargetTriple());
      Linked.setDataLayout(Device->getDataLayout());
    } else if (Linked.getTargetTriple() != Device->getTargetTriple() ||
               Linked.getDataLayout() != Device->getDataLayout())
      Fail("Device bitcode target/layout mismatch");
    CollectKernels(*Device, Image.getString("manifest"), Pass.kind, Kernels);
    if (Linker::linkModules(Linked, std::move(Device)))
      Fail("Device bitcode linking failed");
  }
}

static void CreateKernelTable(Module &Device, const KernelMap &Kernels) {
  LLVMContext &Ctx = Device.getContext();
  auto *Word = Type::getInt32Ty(Ctx);
  auto *Record = StructType::get(Ctx, {PointerType::getUnqual(Ctx), Word});
  SmallVector<Constant *> Records;
  for (const auto &[Id, Value] : Kernels) {
    const auto &Schema = *Value.getAsObject();
    auto *Entry = Device.getFunction(*Schema.getString("entry"));
    // The support library is built with -ffreestanding, so its functions
    // carry "no-builtins" and kernel code does not, and LLVM inlines such a
    // callee only into a caller that has the attribute too. The SFPU and
    // compute helpers therefore reach kernel code only once the kernel body
    // sits in arc_device_boot. Left to the cost model, that stopped once the
    // body passed a size threshold: every helper stayed a call and a SmolLM2
    // decode step took 0.2 ms longer. With one kernel per processor,
    // arc_device_boot calls the entry directly, so always inline it.
    Entry->addFnAttr(Attribute::AlwaysInline);
    Records.push_back(ConstantStruct::get(
        Record, {Entry, ConstantInt::get(Word, *Schema.getInteger("capture_bytes"))}));
  }
  DefineGlobal(Device, "arc_kernel_count", ConstantInt::get(Word, Records.size()));
  DefineGlobal(Device, "arc_kernel_table",
               ConstantArray::get(ArrayType::get(Record, Records.size()), Records));
}

// The manifest is the only per-processor part of an image, so it is compiled
// separately and linked next to the shared device object.
static FS::path EmitManifest(const Configuration &Config, const Module &Device,
                             const KernelMap &Kernels, const Processor &Target,
                             const FS::path &Directory) {
  json::Array Schemas;
  for (const auto &[Id, Value] : Kernels)
    Schemas.push_back(Value);
  std::string Catalogue;
  raw_string_ostream(Catalogue) << json::Value(
      json::Object{{"format", blackhole::linked_image_format},
                   {"launch_abi", blackhole::launch_abi},
                   {"profile", blackhole::profile},
                   {"processor", Target.name},
                   {"kernels", std::move(Schemas)}});
  LLVMContext Ctx;
  Module Manifest("arc.manifest", Ctx);
  Manifest.setTargetTriple(Device.getTargetTriple());
  Manifest.setDataLayout(Device.getDataLayout());
  auto *Data = ConstantDataArray::getString(Ctx, Catalogue, false);
  auto *Global = new GlobalVariable(Manifest, Data->getType(), true, GlobalValue::ExternalLinkage,
                                    Data, "arc_kernel_manifest");
  Global->setSection(".arc.kernel");
  Global->setAlignment(Align(1));
  const auto Stem = "manifest-" + std::string(Target.name);
  WriteBitcode(Manifest, Directory / (Stem + ".bc"));
  RunDeviceClang(Config, {"-x", "ir", "-c", (Directory / (Stem + ".bc")).string(), "-o",
                          (Directory / (Stem + ".o")).string()});
  return Directory / (Stem + ".o");
}

static FS::path WriteScript(const Processor &Target, const FS::path &Directory) {
  auto Path = Directory / (std::string(Target.name) + ".ld");
  auto Stream = OpenOutput(Path);
  raw_fd_ostream &Output = *Stream;
  const auto Symbol = [&](StringRef Name, uint32_t Value) {
    Output << Name << " = " << format_hex(Value, 0) << ";\n";
  };
  Symbol("__arc_icache_invalidate_mask", Target.icache_mask);
  Symbol("__arc_icache_invalidate_register", blackhole::icache_invalidate_register);
  Symbol("__arc_launch_packet_bytes", blackhole::launch_packet_bytes);
  Output << "MEMORY {\n"
         << "  l1 (rwx) : ORIGIN = " << format_hex(Target.window, 0)
         << ", LENGTH = " << format_hex(blackhole::image_window_bytes, 0) << "\n"
         << "  local (rw) : ORIGIN = " << format_hex(blackhole::local_memory_begin, 0)
         << ", LENGTH = " << format_hex(Target.local_bytes, 0) << "\n"
         << "}\n"
         << "INCLUDE \"" << ARC_DEVICE_SCRIPT << "\"\n";
  return Path;
}

// The device library keeps the DST mode that arc_compute_hw_startup's last
// argument sets in arc_compute_dest_32bit (blackhole_compute.cpp), and reads
// it on every SFPU row load and store. If every call passes the same constant
// mode, start the flag in that mode. Every store then writes the initial
// value, so the optimizer folds the flag to a constant, which keeps those
// loads and stores as cheap as before float32 DST existed. A bfloat16 image
// needs no help, because the flag already starts as false.
static void InitializeDestMode(Module &Device) {
  auto *Startup = Device.getFunction("arc_compute_hw_startup");
  auto *Flag = Device.getGlobalVariable("arc_compute_dest_32bit");
  if (!Startup || !Flag || !Flag->hasInitializer())
    return;
  std::optional<uint64_t> Mode;
  for (const User *Caller : Startup->users()) {
    const auto *Call = dyn_cast<CallBase>(Caller);
    if (!Call || Call->getCalledOperand() != Startup || Call->arg_size() == 0)
      return;
    const auto *Argument = dyn_cast<ConstantInt>(Call->getArgOperand(Call->arg_size() - 1));
    if (!Argument || (Mode && *Mode != Argument->getZExtValue()))
      return;
    Mode = Argument->getZExtValue();
  }
  if (Mode == static_cast<uint64_t>(arc::dst_accumulation::float32))
    Flag->setInitializer(ConstantInt::get(Flag->getValueType(), 1));
}

static void Optimize(Module &Device) {
  InitializeDestMode(Device);
  internalizeModule(Device, [](const GlobalValue &Value) {
    return is_contained({"arc_device_boot", "arc_launch"}, Value.getName());
  });
  // Kernel code reaches arc_device_boot through a chain of single-caller
  // functions (entry, lambdas, the kernel's run function). LLVM inlines those
  // only while each stays under a size threshold, and one that does not keeps
  // the helpers below it out of line (see CreateKernelTable). Inlining a
  // function into its only caller adds no code, so always do it for kernel
  // code; the support library's functions keep the usual cost model.
  for (Function &F : Device) {
    if (F.isDeclaration() || !F.hasLocalLinkage() || !F.hasOneUse() ||
        F.hasFnAttribute(Attribute::NoInline) || F.hasFnAttribute("no-builtins"))
      continue;
    const auto *Call = dyn_cast<CallBase>(F.user_back());
    if (Call && Call->getCalledFunction() == &F && Call->getFunction() != &F)
      F.addFnAttr(Attribute::AlwaysInline);
  }
  LoopAnalysisManager Loops;
  FunctionAnalysisManager Functions;
  CGSCCAnalysisManager CallGraph;
  ModuleAnalysisManager Modules;
  PassBuilder Passes;
  Passes.registerModuleAnalyses(Modules);
  Passes.registerCGSCCAnalyses(CallGraph);
  Passes.registerFunctionAnalyses(Functions);
  Passes.registerLoopAnalyses(Loops);
  Passes.crossRegisterProxies(Loops, Functions, CallGraph, Modules);
  auto Pipeline = Passes.buildPerModuleDefaultPipeline(OptimizationLevel::O2);
  Pipeline.addPass(GlobalDCEPass());
  Pipeline.run(Device, Modules);
  if (verifyModule(Device, &errs()))
    Fail("Optimized device link failed verification");
}

static void EmbedImages(const Configuration &Config, const FS::path &Directory,
                        ArrayRef<FS::path> Elves) {
  LLVMContext Ctx;
  Module Registration("arc.embedded.image", Ctx);
  Triple Host(Config.HostTriple);
  Registration.setTargetTriple(Host);
  Registration.setDataLayout(Host.computeDataLayout());
  auto *Constructor =
      Function::Create(FunctionType::get(Type::getVoidTy(Ctx), false), GlobalValue::InternalLinkage,
                       "arc.register.image", Registration);
  IRBuilder<> Builder(BasicBlock::Create(Ctx, "entry", Constructor));
  auto Register = Registration.getOrInsertFunction("arc_register_device_image", Builder.getVoidTy(),
                                                   Builder.getPtrTy(), Builder.getInt64Ty());
  for (const FS::path &Path : Elves) {
    auto Elf = ReadFile(Path);
    auto *Data = ConstantDataArray::getString(Ctx, Elf->getBuffer(), false);
    auto *Image = new GlobalVariable(Registration, Data->getType(), true,
                                     GlobalValue::PrivateLinkage, Data, "arc.device.image");
    Image->setSection(".rodata.arc.image");
    Image->setAlignment(Align(16));
    Builder.CreateCall(Register, {Image, Builder.getInt64(Elf->getBufferSize())});
  }
  Builder.CreateRetVoid();
  appendToGlobalCtors(Registration, Constructor, 101);
  if (verifyModule(Registration, &errs()))
    Fail("Invalid embedded-image registration module");
  WriteBitcode(Registration, Directory / "registration.bc");
  Run({Config.Clang, "--target=" + Config.HostTriple, "-fPIC", "-O2", "-c",
       (Directory / "registration.bc").string(), "-o", (Directory / "registration.o").string()},
      Config.Verbose);
}

static FS::path CompileDevice(const Configuration &Config, Module &Device, const KernelMap &Kernels,
                              const FS::path &SupportPath, const FS::path &Directory,
                              const std::string &Stem) {
  if (!FS::is_regular_file(SupportPath))
    Fail("Missing ARC device-link support file: " + SupportPath.string());
  auto Support = ReadModule(ReadFile(SupportPath)->getMemBufferRef(), Device.getContext());
  if (Support->getTargetTriple() != Device.getTargetTriple() ||
      Support->getDataLayout() != Device.getDataLayout() ||
      Linker::linkModules(Device, std::move(Support)))
    Fail("ARC device support is incompatible with kernel bitcode");
  CreateKernelTable(Device, Kernels);
  WriteBitcode(Device, Directory / (Stem + ".linked.bc"));
  Optimize(Device);
  WriteBitcode(Device, Directory / (Stem + ".optimized.bc"));
  auto Object = Directory / (Stem + ".o");
  RunDeviceClang(Config, {"-x", "ir", "-O2", "-c", (Directory / (Stem + ".optimized.bc")).string(),
                          "-o", Object.string()});
  return Object;
}

static void LinkDevice(const Configuration &Config, const Images &Input,
                       const FS::path &Directory) {
  for (std::string Path : {ARC_DEVICE_STARTUP, ARC_DEVICE_MEMORY, ARC_DEVICE_SCRIPT})
    if (!FS::is_regular_file(Path))
      Fail("Missing ARC device-link support file: " + Path);
  struct PassLink {
    std::unique_ptr<Module> Device;
    KernelMap Kernels;
    FS::path Object;
  };
  LLVMContext Ctx;
  std::map<const blackhole::device_pass *, PassLink> Passes;
  SmallVector<FS::path> Elves;
  for (const Processor &Target : blackhole::processors) {
    const auto &Pass = *Target.pass;
    auto [Found, Inserted] = Passes.try_emplace(&Pass);
    auto &Linked = Found->second;
    if (Inserted) {
      Linked.Device = std::make_unique<Module>("arc.device.link", Ctx);
      MergeDevice(*Linked.Device, Input, Pass, Linked.Kernels);
      const bool Compute = Pass.kind == blackhole::kernel_compute;
      if (!Linked.Kernels.empty())
        Linked.Object = CompileDevice(
            Config, *Linked.Device, Linked.Kernels,
            Compute ? ARC_DEVICE_COMPUTE_SUPPORT_PREFIX + std::string(Pass.name) + ".bc"
                    : ARC_DEVICE_SUPPORT,
            Directory, Compute ? "device-" + std::string(Pass.name) : "device");
    }
    if (Linked.Kernels.empty())
      continue;
    auto Manifest = EmitManifest(Config, *Linked.Device, Linked.Kernels, Target, Directory);
    auto Script = WriteScript(Target, Directory);
    Elves.push_back(Directory / ("device-" + std::string(Target.name) + ".elf"));
    // The backend calls memcpy, memmove, memset, and memcmp for copies, fills,
    // and comparisons that are large or of unknown size. The memory object
    // between --start-lib and --end-lib is a lazy member: lld links it only
    // into an image that calls one of them.
    RunDeviceClang(Config,
                   {"-nostdlib", "-static", "-fuse-ld=lld", "-Wl,-T," + Script.string(),
                    "-Wl,--no-undefined,--emit-relocs,-z,max-page-size=16", ARC_DEVICE_STARTUP,
                    Linked.Object.string(), Manifest.string(), "-Wl,--start-lib", ARC_DEVICE_MEMORY,
                    "-Wl,--end-lib", "-o", Elves.back().string()});
  }
  if (Elves.empty())
    Fail("Device link has no kernel entry points");
  EmbedImages(Config, Directory, Elves);
}

} // namespace

int arc::compiler::Link(const Configuration &Config, Arguments Args) {
  if (Args.empty())
    Fail("--arc-link needs a link command");
  FS::path Output = "a.out";
  auto Input = ExtractImages(FindInputs(ArrayRef(Args).drop_front(), Output));
  std::unique_ptr<TemporaryDirectory> Temp;
  if (!Input.empty()) {
    if (any_of(
            Args,
            [](StringRef Arg) { return is_contained({"-r", "--relocatable", "-shared"}, Arg); }) ||
        !Triple(Config.HostTriple).isOSBinFormatELF())
      Fail("ARC offload linking currently supports final ELF executable links "
           "only");
    Temp = std::make_unique<TemporaryDirectory>(Output, "arc-link", Config.SaveTemps);
    LinkDevice(Config, Input, Temp->Path);
    Args.insert(Args.begin() + 1, (Temp->Path / "registration.o").string());
#ifdef ARC_RUNTIME_LIBRARY
    // UMD is a shared library; record its directory so a UMD outside the
    // default search path still loads.
    append_range(Args,
                 Arguments{ARC_RUNTIME_LIBRARY, ARC_UMD_LIBRARY, "-rpath", ARC_UMD_LIBRARY_DIR});
#endif
    Args.emplace_back(ARC_ARGUMENTS_LIBRARY);
  }
  return Execute(Args, Config.Verbose);
}
