/* Synthetic host identities. All objects use this same C ABI. */
typedef int (*Entry)(int);
extern Entry const old_registration, new_registration;
int old_entry(int);
int new_entry(int);
int old_stub(int);
int new_stub(int);
int launch(int);
int dispatch(Entry, int);
