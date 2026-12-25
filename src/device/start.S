.section .text.boot,"ax",@progbits
.globl _start
.type _start,@function
_start:
  .option push
  .option norelax
  la gp, __global_pointer$
  .option pop
  la sp, __stack_top
  # Invalidate the instruction cache. Skipped when the mask is 0 (NCRISC).
  # See blackhole_target.hpp.
  lui t1, %hi(__arc_icache_invalidate_mask)
  addi t1, t1, %lo(__arc_icache_invalidate_mask)
  beqz t1, .Lcleared
  lui t0, %hi(__arc_icache_invalidate_register)
  addi t0, t0, %lo(__arc_icache_invalidate_register)
  sw t1, 0(t0)
.Lcleared:
  fence iorw, iorw
  la t0, __bss_start
  la t1, __bss_end
.Lclear:
  bgeu t0, t1, .Lboot
  sw zero, 0(t0)
  addi t0, t0, 4
  j .Lclear
.Lboot:
  call arc_device_boot
.Ldone:
  j .Ldone
.size _start, .-_start
.section .note.GNU-stack,"",@progbits