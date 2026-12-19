# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Alvaro Exposito Martinez
# =============================================================================
# 2DeteCT slices (detector 2) used in the sequential experiments: the middle
# slice of each sample, so that every slice comes from a different object.
# train_slices: the 36 samples of the training set (slices 2831-4530).
# validation_slices, calibration_slices: 4 and 2 slices of each of the 5 samples
# of the validation set (slices 4531-4780). The first ones are for the curves
# during training; the others, for the scale factor between mode 1 and mode 2.
# test_slices: the 5 samples of the test set (slices 4781-5000).
# The sets are deteCT's ("train", "validation" and "test", query
# "detector==2"); a slice that is not in its set stops the script.

train_slices = [
    2856, 2906, 2956, 3006, 3051, 3091, 3136, 3186, 3236, 3286, 3336, 3386,
    3421, 3456, 3501, 3546, 3596, 3646, 3696, 3746, 3786, 3826, 3871, 3911,
    3956, 4006, 4056, 4106, 4156, 4206, 4256, 4306, 4356, 4406, 4456, 4506,
]  # fmt: skip

validation_slices = [
    4536, 4546, 4561, 4571, 4586, 4596, 4611, 4621, 4636, 4646,
    4661, 4671, 4686, 4696, 4711, 4721, 4736, 4746, 4761, 4771,
]  # fmt: skip

calibration_slices = [4541, 4566, 4591, 4616, 4641, 4666, 4691, 4716, 4741, 4766]

test_slices = [4806, 4856, 4906, 4956, 4991]

# test_slices_50: 10 slices of each of the 5 test samples, evenly spaced and
# including the slice of test_slices (every 4 slices; every 2 in sample 109,
# which has only slices 4981-5000)
test_slices_50 = [
    4786, 4790, 4794, 4798, 4802, 4806, 4810, 4814, 4818, 4822,
    4836, 4840, 4844, 4848, 4852, 4856, 4860, 4864, 4868, 4872,
    4886, 4890, 4894, 4898, 4902, 4906, 4910, 4914, 4918, 4922,
    4936, 4940, 4944, 4948, 4952, 4956, 4960, 4964, 4968, 4972,
    4981, 4983, 4985, 4987, 4989, 4991, 4993, 4995, 4997, 4999,
]  # fmt: skip
