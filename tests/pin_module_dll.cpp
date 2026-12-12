#include <windows.h>
#include "platform.h"
extern "C" __declspec(dllexport) int pin_me() { return plat::pin_module((const void *) &pin_me) ? 1 : 0; }
