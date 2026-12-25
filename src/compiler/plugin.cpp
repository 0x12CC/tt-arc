#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/Internalize.h"

#include <algorithm>
#include <iterator>

#include "blackhole_target.hpp"

using namespace llvm;
namespace blackhole = arc::detail::blackhole;

namespace {

struct Field {
  Type *Ty;
  uint64_t Offset;
  uint64_t WireOffset = 0;
  int AccessorMember = blackhole::capture_scalar;
};

struct Closure {
  StructType *Ty;
  SmallVector<Field> Fields;
  uint64_t Bytes = 0;
};

} // namespace

static std::string Hash(StringRef Text) { return std::to_string(xxh3_64bits(Text)); }

static std::string EntryName(StringRef Id) { return "arc_kernel_" + Hash(Id); }

// The source hash keeps TU-local kernel names unique across the program.
static std::string KernelId(Value *Anchor) {
  auto *G = cast<GlobalVariable>(Anchor->stripPointerCasts());
  return Hash(G->getParent()->getSourceFileName()) + ":" + G->getName().str();
}

static void CollectFields(Type *Ty, const DataLayout &DL, uint64_t Offset,
                          SmallVectorImpl<Field> &Fields) {
  if (Ty->isFloatTy() || Ty->isDoubleTy() ||
      (Ty->isIntegerTy() && is_contained({8u, 16u, 32u, 64u}, Ty->getIntegerBitWidth()))) {
    Fields.push_back({Ty, Offset});
    return;
  }
  auto *ST = dyn_cast<StructType>(Ty);
  if (!ST)
    report_fatal_error("ARC: kernels may only capture scalars and accessors");
  size_t First = Fields.size();
  const StructLayout *SL = DL.getStructLayout(ST);
  for (unsigned I = 0; I < ST->getNumElements(); ++I)
    CollectFields(ST->getElementType(I), DL, Offset + SL->getElementOffset(I), Fields);
  if (!ST->hasName())
    return;
  if (ST->getName().starts_with("struct.arc::detail::accessor_descriptor")) {
    const int Tags[] = {blackhole::capture_base_address, blackhole::capture_page_bytes,
                        blackhole::capture_bank_count, blackhole::capture_bank_table_address};
    for (size_t I = 0; I < std::size(Tags); ++I)
      Fields[First + I].AccessorMember = Tags[I];
  }
  // A circular buffer's page count, stream, and format follow its storage
  // descriptor, so launch can check them against the allocation.
  if (ST->getName().starts_with("struct.arc::detail::circular_buffer_descriptor")) {
    Fields[First + 4].AccessorMember = blackhole::capture_page_count;
    Fields[First + 5].AccessorMember = blackhole::capture_stream;
    Fields[First + 6].AccessorMember = blackhole::capture_format;
  }
  if (ST->getName().starts_with("struct.arc::detail::semaphore_descriptor"))
    Fields[First].AccessorMember = blackhole::capture_semaphore;
}

static Closure GetClosure(Value *Object, Value *IsEmpty) {
  auto *Alloca = cast<AllocaInst>(Object->stripPointerCasts());
  Closure C{cast<StructType>(Alloca->getAllocatedType())};
  if (cast<ConstantInt>(IsEmpty)->isZero())
    CollectFields(C.Ty, Alloca->getDataLayout(), 0, C.Fields);
  // Each field starts at a multiple of its size, up to a word, the most a RISC
  // loads at once. Without the padding, a byte field would leave every field
  // after it misaligned, to be loaded a byte at a time.
  for (Field &F : C.Fields) {
    const uint64_t Size = F.Ty->getPrimitiveSizeInBits() / 8;
    F.WireOffset = alignTo(C.Bytes, std::min<uint64_t>(Size, 4));
    C.Bytes = F.WireOffset + Size;
  }
  if (C.Bytes > blackhole::max_capture_bytes)
    report_fatal_error("ARC: kernel captures exceed " + Twine(blackhole::max_capture_bytes) +
                       " bytes");
  return C;
}

static json::Object KernelSchema(StringRef Id, Value *Kind, const Closure &C) {
  json::Array Fields;
  for (const Field &F : C.Fields)
    Fields.push_back(json::Object{{"offset", F.WireOffset}, {"accessor_member", F.AccessorMember}});
  return json::Object{{"abi_version", blackhole::capture_abi},
                      {"entry", EntryName(Id)},
                      {"kernel_id", Id.str()},
                      {"kind", cast<ConstantInt>(Kind)->getZExtValue()},
                      {"capture_bytes", C.Bytes},
                      {"fields", std::move(Fields)}};
}

static SmallVector<CallInst *> MarkerCalls(Module &M, StringRef Name) {
  SmallVector<CallInst *> Calls;
  if (Function *F = M.getFunction(Name))
    for (User *U : F->users())
      Calls.push_back(cast<CallInst>(U));
  return Calls;
}

static void CopyField(IRBuilder<> &B, Type *Ty, Value *From, Align FromAlign, uint64_t FromOffset,
                      Value *To, Align ToAlign, uint64_t ToOffset) {
  Value *Source = B.CreateConstGEP1_64(B.getInt8Ty(), From, FromOffset);
  Value *Target = B.CreateConstGEP1_64(B.getInt8Ty(), To, ToOffset);
  B.CreateAlignedStore(B.CreateAlignedLoad(Ty, Source, commonAlignment(FromAlign, FromOffset)),
                       Target, commonAlignment(ToAlign, ToOffset));
}

static Function *CreateEntry(Function &Wrapper, StringRef Name, const Closure &C) {
  Module &M = *Wrapper.getParent();
  if (M.getFunction(Name))
    report_fatal_error("ARC: kernel name used by more than one kernel");
  LLVMContext &Ctx = M.getContext();
  auto *Ty = FunctionType::get(Type::getVoidTy(Ctx), {PointerType::getUnqual(Ctx)}, false);
  Function *Entry = Function::Create(Ty, GlobalValue::ExternalLinkage, Name, M);
  // The wrapper's attributes, its target CPU and features among them. The
  // inliner refuses to inline a callee whose target attributes differ from
  // its caller's, and kernel_entry not inlined keeps its copy of the closure.
  Entry->addFnAttrs(AttrBuilder(Ctx, Wrapper.getAttributes().getFnAttrs()));
  IRBuilder<> B(BasicBlock::Create(Ctx, "entry", Entry));
  AllocaInst *Object = B.CreateAlloca(C.Ty);
  // arc_device_boot passes the launch packet's captures, which start on a
  // capture_alignment boundary.
  for (const Field &F : C.Fields)
    CopyField(B, F.Ty, Entry->getArg(0), Align(blackhole::capture_alignment), F.WireOffset, Object,
              Object->getAlign(), F.Offset);
  B.CreateCall(&Wrapper, {Object});
  B.CreateRetVoid();
  return Entry;
}

static SmallVector<Function *> AnnotatedFunctions(Module &M, StringRef Annotation) {
  SmallVector<Function *> Functions;
  GlobalVariable *G = M.getGlobalVariable("llvm.global.annotations");
  if (!G || !G->hasInitializer())
    return Functions;
  for (Value *Op : G->getInitializer()->operands()) {
    auto *Record = cast<ConstantStruct>(Op);
    StringRef Text;
    if (getConstantStringInfo(Record->getOperand(1), Text) && Text == Annotation)
      Functions.push_back(cast<Function>(Record->getOperand(0)->stripPointerCasts()));
  }
  return Functions;
}

static void StripHostCode(Module &M, const SmallPtrSetImpl<const GlobalValue *> &Roots,
                          ModuleAnalysisManager &MAM) {
  // Annotations, llvm.used and constructors would otherwise keep host code.
  for (GlobalVariable &G : make_early_inc_range(M.globals()))
    if (G.getName().starts_with("llvm."))
      G.eraseFromParent();
  internalizeModule(M, [&](const GlobalValue &G) { return Roots.count(&G); });
  GlobalDCEPass().run(M, MAM);
  for (Function &F : M) {
    if (F.hasPersonalityFn())
      report_fatal_error("ARC: device code cannot use exceptions: " + F.getName());
    F.removeFnAttr(Attribute::NoInline);
    F.removeFnAttr(Attribute::OptimizeNone);
  }
}

static void CheckCatalogue(Value *PathArg, json::Object Schema) {
  StringRef Path;
  getConstantStringInfo(PathArg, Path);
  auto Buffer = MemoryBuffer::getFile(Path);
  if (!Buffer)
    report_fatal_error("ARC: kernel sources must be compiled with arc++");
  Expected<json::Value> Catalogue = json::parse((*Buffer)->getBuffer());
  if (!Catalogue)
    report_fatal_error(Catalogue.takeError());
  const json::Array *Kernels = Catalogue->getAsObject()->getArray("kernels");
  if (!is_contained(*Kernels, json::Value(std::move(Schema))))
    report_fatal_error("ARC: host and device disagree on kernel captures");
}

static void EmitPacking(Function &Wrapper, StringRef Id, const Closure &C) {
  Module &M = *Wrapper.getParent();
  Wrapper.deleteBody();
  Wrapper.setLinkage(GlobalValue::InternalLinkage);
  Wrapper.setComdat(nullptr);
  IRBuilder<> B(BasicBlock::Create(M.getContext(), "pack", &Wrapper));
  PointerType *Ptr = B.getPtrTy();
  FunctionCallee Begin =
      M.getOrInsertFunction("arc_host_begin_arguments", Ptr, Ptr, Ptr, B.getInt32Ty());
  Value *Packet =
      B.CreateCall(Begin, {Wrapper.getArg(0), B.CreateGlobalString(Id), B.getInt32(C.Bytes)});
  // The packet is a byte vector with no alignment the plugin can rely on.
  for (const Field &F : C.Fields)
    CopyField(B, F.Ty, Wrapper.getArg(1), Align(1), F.Offset, Packet, Align(1), F.WireOffset);
  B.CreateRetVoid();
}

namespace {

struct PrepareDevicePass : PassInfoMixin<PrepareDevicePass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    SmallPtrSet<const GlobalValue *, 8> Roots;
    json::Array Kernels;
    for (CallInst *Marker : MarkerCalls(M, "arc_device_kernel_identity")) {
      std::string Id = KernelId(Marker->getArgOperand(0));
      Closure C = GetClosure(Marker->getArgOperand(1), Marker->getArgOperand(2));
      Roots.insert(CreateEntry(*Marker->getFunction(), EntryName(Id), C));
      Kernels.push_back(KernelSchema(Id, Marker->getArgOperand(3), C));
      Marker->eraseFromParent();
    }
    for (Function *F : AnnotatedFunctions(M, "arc_device_function"))
      Roots.insert(F);
    // The data-movement pass marks a compute kernel, so arc++ knows to run the
    // TRISC passes.
    bool HasCompute = false;
    for (CallInst *Marker : MarkerCalls(M, "arc_device_compute_kernel_present")) {
      HasCompute = true;
      Marker->eraseFromParent();
    }
    bool HasDeviceCode = !Roots.empty();
    StripHostCode(M, Roots, MAM);

    std::string Catalogue;
    raw_string_ostream(Catalogue) << json::Value(
        json::Object{{"format", blackhole::catalogue_format},
                     {"profile", blackhole::profile},
                     {"has_device_code", HasDeviceCode},
                     {"has_compute_kernels", HasCompute},
                     {"kernels", std::move(Kernels)}});
    LLVMContext &Ctx = M.getContext();
    M.getOrInsertNamedMetadata("arc.kernel.catalogue")
        ->addOperand(MDNode::get(Ctx, MDString::get(Ctx, Catalogue)));
    return PreservedAnalyses::none();
  }
};

struct CompilePass : PassInfoMixin<CompilePass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
    if (M.getTargetTriple().isRISCV32())
      return PrepareDevicePass().run(M, MAM);
    SmallVector<CallInst *> Markers = MarkerCalls(M, "arc_host_pack_uncompiled");
    for (CallInst *Marker : Markers) {
      std::string Id = KernelId(Marker->getArgOperand(3));
      Closure C = GetClosure(Marker->getArgOperand(1), Marker->getArgOperand(4));
      CheckCatalogue(Marker->getArgOperand(2), KernelSchema(Id, Marker->getArgOperand(5), C));
      EmitPacking(*Marker->getFunction(), Id, C);
    }
    return Markers.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "llvmARC", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            PB.registerPipelineStartEPCallback(
                [](ModulePassManager &MPM, OptimizationLevel) { MPM.addPass(CompilePass()); });
          }};
}
