#include <windows.h>
#include <stdio.h>
int main(int argc, char ** argv) {
    int bad = 0;
    for (int pin = 0; pin < 2; pin++) {
        HMODULE h = LoadLibraryA("pindll.dll");
        if (!h) { printf("FAIL load\n"); return 1; }
        if (pin) { int (*f)() = (int (*)()) GetProcAddress(h, "pin_me"); if (!f || !f()) { printf("FAIL pin call\n"); return 1; } }
        FreeLibrary(h);
        const bool still = GetModuleHandleA("pindll.dll") != nullptr;
        printf("%s: after FreeLibrary the module is %s\n", pin ? "pinned" : "unpinned", still ? "still loaded" : "unloaded");
        if (pin != (int) still) bad++;
    }
    printf(bad ? "FAIL\n" : "ok\n");
    return bad;
}
