from .injectivity import distinct_addresses


def write_values(destination, values):
    if not destination.writable or not distinct_addresses(destination.layout):
        raise ValueError('destination does not have independent writable cells')
    addresses = tuple(destination.layout.addresses())
    values = tuple(float(value) for value in values)
    if len(values) != len(addresses):
        raise ValueError('destination element count mismatch')
    for address, value in zip(addresses, values):
        destination.storage.write(address, value)
