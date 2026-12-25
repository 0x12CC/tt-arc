/* arc++ --arc-link includes this script from a per-processor script that
   defines the l1 and local MEMORY regions and the __arc_* symbols, all taken
   from src/compiler/blackhole_target.hpp. */
OUTPUT_ARCH(riscv)
ENTRY(_start)

PHDRS {
  launch PT_LOAD FLAGS(6);
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}

SECTIONS {
  .arc.launch : ALIGN(64) { KEEP(*(.arc.launch)) } > l1 :launch
  /* No alignment beyond the instructions' own. Every reset PC is a full
     32-bit register (tt-isa-documentation SoftReset.md), BRISC's jal from
     address 0 needs only an even target, and the instruction cache works in
     16-byte lines with no larger fetch boundary (InstructionCache.md). */
  .text : {
    KEEP(*(.text.boot))
    *(.text .text.*)
  } > l1 :text
  .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) } > l1 :text
  .data : ALIGN(16) {
    /* The RISC-V convention: gp-relative 12-bit offsets reach 2 KiB either way. */
    __global_pointer$ = . + 0x800;
    *(.data .data.* .sdata .sdata.*)
  } > l1 :data
  .bss (NOLOAD) : ALIGN(16) {
    __bss_start = .;
    *(.bss .bss.* .sbss .sbss.* COMMON)
    . = ALIGN(4);
    __bss_end = .;
  } > l1 :data
  __stack_bottom = ORIGIN(local);
  __stack_top = ORIGIN(local) + LENGTH(local);
  /* The JSON manifest. Only the host reads it, by section header, so it takes
     no space in the image window. */
  .arc.kernel 0 (INFO) : { KEEP(*(.arc.kernel)) }
  .riscv.attributes 0 : { *(.riscv.attributes) }
  /DISCARD/ : { *(.comment .eh_frame .eh_frame.* .note.GNU-stack) }
}

ASSERT(SIZEOF(.arc.launch) == __arc_launch_packet_bytes, "invalid ARC launch packet size")
ASSERT(ADDR(.arc.launch) == ORIGIN(l1), "ARC launch packet must start the image window")