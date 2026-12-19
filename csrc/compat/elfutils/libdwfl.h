#pragma once

// Minimal ABI-compatible fallback declarations for <elfutils/libdwfl.h>.
// Placed behind system include directories via `-idirafter`, so hosts with
// elfutils-devel installed always use the system header instead.
// DeepJIT loads libdw.so.1 dynamically via dlopen()/dlsym() at runtime.

#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t Dwarf_Addr;
typedef uint64_t Dwarf_Word;
typedef uint64_t GElf_Addr;
typedef uint32_t GElf_Word;

typedef struct Elf Elf;
typedef struct GElf_Shdr GElf_Shdr;
typedef struct Dwfl Dwfl;
typedef struct Dwfl_Module Dwfl_Module;
typedef struct Dwfl_Line Dwfl_Line;

typedef struct {
    int (*find_elf)(Dwfl_Module* mod, void** userdata,
                    const char* modname, Dwarf_Addr base,
                    char** file_name, Elf** elfp);

    int (*find_debuginfo)(Dwfl_Module* mod, void** userdata,
                          const char* modname, Dwarf_Addr base,
                          const char* file_name,
                          const char* debuglink_file, GElf_Word debuglink_crc,
                          char** debuginfo_file_name);

    int (*section_address)(Dwfl_Module* mod, void** userdata,
                           const char* modname, Dwarf_Addr base,
                           const char* secname,
                           GElf_Word shndx, const GElf_Shdr* shdr,
                           Dwarf_Addr* addr);

    char** debuginfo_path;
} Dwfl_Callbacks;

extern Dwfl* dwfl_begin(const Dwfl_Callbacks* callbacks);
extern int dwfl_linux_proc_report(Dwfl* dwfl, pid_t pid);
extern int dwfl_report_end(Dwfl* dwfl,
                           int (*removed)(Dwfl_Module*, void*,
                                          const char*, Dwarf_Addr,
                                          void* arg),
                           void* arg);
extern Dwfl_Module* dwfl_addrmodule(Dwfl* dwfl, Dwarf_Addr address);
extern const char* dwfl_module_addrname(Dwfl_Module* mod, GElf_Addr address);
extern Dwfl_Line* dwfl_module_getsrc(Dwfl_Module* mod, Dwarf_Addr addr);
extern const char* dwfl_lineinfo(Dwfl_Line* line, Dwarf_Addr* addr,
                                 int* linep, int* colp,
                                 Dwarf_Word* mtime, Dwarf_Word* length);
extern int dwfl_linux_proc_find_elf(Dwfl_Module* mod, void** userdata,
                                    const char* module_name, Dwarf_Addr base,
                                    char** file_name, Elf** elfp);

#ifdef __cplusplus
}
#endif
