#pragma once

#include "blackhole_target.hpp"

#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

// What arc++'s two modes share: the driver (driver.cpp), and the linker wrapper
// (linker_wrapper.cpp), which the driver runs as `arc++ --arc-link=<host
// triple>` in place of Clang's link job. Both report a failure by throwing: an
// int is an exit status, and any std::exception is an error message. RunTool
// turns either into the exit code.
namespace arc::compiler {

using Arguments = std::vector<std::string>;

// The --arc-* options override these (see ParseArguments in driver.cpp).
struct Configuration {
  std::string Clang = ARC_CLANG_EXECUTABLE;
  std::string Self, Plugin;
  std::string Include = ARC_DEFAULT_INCLUDE;
  std::string Sysroot = ARC_DEFAULT_SYSROOT;
  std::string Cxx = ARC_DEFAULT_CXX_INCLUDE;
  std::string CxxConfig = ARC_DEFAULT_CXX_CONFIG;
  std::string HostTriple; // set only in link mode
  bool HostOnly = false;
  bool SaveTemps = false;
  bool Verbose = false;
};

// Link mode. Args is the native link command: links the device images of its
// inputs, adds them to the command, and runs it.
int Link(const Configuration &Config, Arguments Args);

[[noreturn]] inline void Fail(const llvm::Twine &Message) {
  throw std::runtime_error(Message.str());
}

inline int RunTool(llvm::StringRef Tool, llvm::function_ref<int()> Body) {
  try {
    return Body();
  } catch (int Status) {
    return Status;
  } catch (const std::exception &Error) {
    llvm::errs() << Tool << ": error: " << Error.what() << '\n';
    return 1;
  }
}

// Runs Args.front() with Args and returns its exit status, or 1 if it could
// not start or crashed. With Verbose, prints the command line first.
inline int Execute(const Arguments &Args, bool Verbose = false) {
  if (Verbose) {
    for (const std::string &Arg : Args) {
      llvm::sys::printArg(llvm::errs(), Arg, true);
      llvm::errs() << ' ';
    }
    llvm::errs() << '\n';
  }
  auto Refs = llvm::to_vector(
      llvm::map_range(Args, [](const std::string &Arg) { return llvm::StringRef(Arg); }));
  int Status = llvm::sys::ExecuteAndWait(Args.front(), Refs);
  return Status < 0 ? 1 : Status;
}

// A working directory for one tool run. With Keep it is <Output>.<Name> and
// stays after the run, for --save-temps. Otherwise it is a new unique
// directory under the system temporary directory and is removed afterwards.
struct TemporaryDirectory {
  std::filesystem::path Path;
  bool Keep;

  TemporaryDirectory(const std::filesystem::path &Output, llvm::StringRef Name, bool Keep)
      : Keep(Keep) {
    if (Keep) {
      Path = Output.string() + "." + Name.str();
      std::filesystem::create_directories(Path);
    } else {
      llvm::SmallString<128> Created;
      if (auto Error = llvm::sys::fs::createUniqueDirectory(Name, Created))
        Fail(Error.message());
      Path = Created.str().str();
    }
  }

  TemporaryDirectory(const TemporaryDirectory &) = delete;
  TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;

  ~TemporaryDirectory() {
    if (!Keep) {
      std::error_code Ignored;
      std::filesystem::remove_all(Path, Ignored);
    }
  }
};

inline std::unique_ptr<llvm::MemoryBuffer> ReadFile(const std::filesystem::path &Path) {
  auto Buffer = llvm::MemoryBuffer::getFile(Path.string());
  if (!Buffer)
    Fail("Cannot read " + Path.string() + ": " + Buffer.getError().message());
  return std::move(*Buffer);
}

inline std::unique_ptr<llvm::raw_fd_ostream>
OpenOutput(const std::filesystem::path &Path,
           llvm::sys::fs::OpenFlags Flags = llvm::sys::fs::OF_None) {
  std::error_code Error;
  auto Stream = std::make_unique<llvm::raw_fd_ostream>(Path.string(), Error, Flags);
  if (Error)
    Fail(Error.message());
  return Stream;
}

inline std::unique_ptr<llvm::Module> ReadModule(llvm::MemoryBufferRef Buffer,
                                                llvm::LLVMContext &Ctx) {
  auto Result = llvm::parseBitcodeFile(Buffer, Ctx);
  if (!Result)
    Fail(llvm::toString(Result.takeError()));
  return std::move(*Result);
}

inline Arguments DeviceTarget() {
  namespace blackhole = arc::detail::blackhole;
  return {std::string("--target=") + blackhole::target_triple,
          std::string("-march=") + blackhole::target_arch,
          std::string("-mabi=") + blackhole::target_abi};
}

// Everything a device package must share with the arc++ that links it.
inline std::string OffloadVersion() {
  namespace blackhole = arc::detail::blackhole;
  return std::string(blackhole::offload_producer) + "/" + blackhole::offload_kind + "/" +
         blackhole::profile + "/" + blackhole::target_triple + "/" + blackhole::target_arch + "/" +
         blackhole::catalogue_format + "/capture-abi-" + std::to_string(blackhole::capture_abi);
}

// The kernel catalogue that the plugin stores in each device module.
inline std::string ReadCatalogue(const llvm::Module &Device) {
  const auto *Metadata = Device.getNamedMetadata("arc.kernel.catalogue");
  const auto *Text =
      Metadata && Metadata->getNumOperands() == 1 && Metadata->getOperand(0)->getNumOperands() == 1
          ? llvm::dyn_cast<llvm::MDString>(Metadata->getOperand(0)->getOperand(0))
          : nullptr;
  if (!Text)
    Fail("Device bitcode has no ARC kernel catalogue");
  return Text->getString().str();
}

inline llvm::json::Object ParseCatalogue(llvm::StringRef Text) {
  auto Parsed = llvm::json::parse(Text);
  if (!Parsed)
    Fail(llvm::toString(Parsed.takeError()));
  auto *Object = Parsed->getAsObject();
  if (!Object || !Object->getArray("kernels"))
    Fail("Invalid ARC kernel catalogue");
  return std::move(*Object);
}

} // namespace arc::compiler
