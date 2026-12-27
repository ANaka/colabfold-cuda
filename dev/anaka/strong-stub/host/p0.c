#include "fixture.h"

#ifndef LAUNCH_ONLY
Entry const old_registration = old_entry;

int old_stub(int x) { return dispatch(old_entry, x); }
int old_entry(int x) { return old_stub(x); }

#ifdef EXTRA_CALLER
int unknown(int x) { return old_stub(x); }
#endif
#endif

#ifndef PAIR_ONLY
int launch(int x) {
#ifdef REFERENCE
    return new_stub(x);
#else
    return old_stub(x);
#endif
}
#endif
