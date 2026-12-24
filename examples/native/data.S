// The files that go into the program, named from the root of the repository
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
#define EMBED(name, file) .globl name; .globl name##_end; .balign 16; name: .incbin file; name##_end: .byte 0
EMBED(demo_model, "build/MODEL.BIN")
EMBED(demo_character, "assets/DEFAULT.GLB")
EMBED(demo_rigmap, "assets/RIGMAP.JSON")
EMBED(demo_map, "examples/native/generated/map.json")
EMBED(demo_vertex, "examples/native/generated/scene.vert")
EMBED(demo_fragment, "examples/native/generated/scene.frag")
#ifdef __linux__
.section .note.GNU-stack,"",%progbits
#endif
