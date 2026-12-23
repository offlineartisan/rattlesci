# Status codes returned by every rsci_* function; see capi/src/abi.rs.
cdef enum:
    RSCI_OK = 0
    RSCI_DECLINED = 1
    RSCI_PANICKED = 2


cdef inline bint check(int status) except -1:
    """True when the crate served the call, False when it declined. Raises on a panic."""
    if status == RSCI_OK:
        return True
    if status == RSCI_DECLINED:
        return False
    raise RuntimeError("a rattle-signal kernel panicked; see stderr for the message")
