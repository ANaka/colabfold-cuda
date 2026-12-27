#include "fixture.h"

Entry const new_registration = new_entry;

int new_stub(int x) { return dispatch(new_entry, x); }
int new_entry(int x) { return new_stub(x); }

/* GNU ld control. No replacement of either original strong definition. */
int __wrap_old_stub(int x) { return new_stub(x); }
