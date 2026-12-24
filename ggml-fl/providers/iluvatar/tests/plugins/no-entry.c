/* Shared library without flagos_iluvatar_plugin_v1 symbol (tests no_entry). */
int flagos_iluvatar_test_unrelated_symbol(void);

int flagos_iluvatar_test_unrelated_symbol(void) {
    return 42;
}
