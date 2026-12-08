def axis_number(axis, rank):
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError('axis out of range')
    return axis % rank
