"""Single-position PyTorch graph. Generated from the frozen BroadVirtue agent."""
import torch
from torch import device
def forward(self, x_1, seat_1, rep_1, pi_1, raw_1, val_1, mode_1):
    slice_1 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 154)
    view = torch.ops.aten.view.default(slice_1, [1, 2, 62]);  slice_1 = None
    slice_2 = torch.ops.aten.slice.Tensor(x_1, 1, 25, 30)
    slice_3 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 25)
    cat = torch.ops.aten.cat.default([slice_2, slice_3], 1);  slice_2 = slice_3 = None
    mul = torch.ops.aten.mul.Tensor(cat, 5);  cat = None
    slice_4 = torch.ops.aten.slice.Tensor(x_1, 1, 159, 164)
    slice_5 = torch.ops.aten.slice.Tensor(view, 2, 55, 60)
    mul_1 = torch.ops.aten.mul.Tensor(slice_5, 7);  slice_5 = None
    round_1 = torch.ops.aten.round.default(mul_1);  mul_1 = None
    sum_1 = torch.ops.aten.sum.dim_IntList(round_1, [1]);  round_1 = None
    div = torch.ops.aten.div.Tensor(sum_1, 20);  sum_1 = None
    add = torch.ops.aten.add.Tensor(slice_4, div);  slice_4 = div = None
    slice_6 = torch.ops.aten.slice.Tensor(x_1, 1, 164, 165)
    rsub = torch.ops.aten.rsub.Scalar(slice_6, 1)
    slice_7 = torch.ops.aten.slice.Tensor(x_1, 1, 165, 166)
    slice_8 = torch.ops.aten.slice.Tensor(x_1, 1, 165, 166)
    rsub_1 = torch.ops.aten.rsub.Scalar(slice_8, 1);  slice_8 = None
    cat_1 = torch.ops.aten.cat.default([slice_7, rsub_1], 1);  slice_7 = rsub_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(rsub, cat_1);  rsub = cat_1 = None
    slice_9 = torch.ops.aten.slice.Tensor(view, 2, 50, 55)
    _tensor_constant0 = self._tensor_constant0
    mul_3 = torch.ops.aten.mul.Tensor(slice_9, _tensor_constant0);  slice_9 = _tensor_constant0 = None
    round_2 = torch.ops.aten.round.default(mul_3);  mul_3 = None
    slice_10 = torch.ops.aten.slice.Tensor(view, 2, 25, 50)
    view_1 = torch.ops.aten.view.default(slice_10, [1, 2, 5, 5]);  slice_10 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(round_2, -1);  round_2 = None
    mul_4 = torch.ops.aten.mul.Tensor(view_1, unsqueeze);  view_1 = unsqueeze = None
    div_1 = torch.ops.aten.div.Tensor(mul_4, 5);  mul_4 = None
    slice_11 = torch.ops.aten.slice.Tensor(view, 2, 0, 25)
    view_2 = torch.ops.aten.view.default(div_1, [1, 2, 25]);  div_1 = None
    slice_12 = torch.ops.aten.slice.Tensor(view, 2, 61, 62)
    mul_5 = torch.ops.aten.mul.Tensor(slice_12, 2);  slice_12 = None
    slice_13 = torch.ops.aten.slice.Tensor(view, 2, 60, 61)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(mul_2, 2);  mul_2 = None
    slice_14 = torch.ops.aten.slice.Tensor(view, 2, 0, 1);  view = None
    ones_like = torch.ops.aten.ones_like.default(slice_14, pin_memory = False);  slice_14 = None
    cat_2 = torch.ops.aten.cat.default([slice_11, view_2, mul_5, slice_13, unsqueeze_1, ones_like], 2);  slice_11 = view_2 = mul_5 = slice_13 = unsqueeze_1 = ones_like = None
    new_zeros = torch.ops.aten.new_zeros.default(x_1, [1, 20], pin_memory = False)
    slice_15 = torch.ops.aten.slice.Tensor(x_1, 1, 154, 159)
    ones_like_1 = torch.ops.aten.ones_like.default(slice_6, pin_memory = False)
    new_zeros_1 = torch.ops.aten.new_zeros.default(x_1, [1, 2], pin_memory = False)
    view_3 = torch.ops.aten.view.default(cat_2, [1, 108]);  cat_2 = None
    new_zeros_2 = torch.ops.aten.new_zeros.default(x_1, [1, 108], pin_memory = False)
    cat_3 = torch.ops.aten.cat.default([mul, new_zeros, slice_15, add, slice_6, ones_like_1, new_zeros_1, view_3, new_zeros_2], 1);  mul = new_zeros = slice_15 = add = slice_6 = ones_like_1 = new_zeros_1 = view_3 = new_zeros_2 = None
    slice_16 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 154)
    view_4 = torch.ops.aten.view.default(slice_16, [-1, 2, 62]);  slice_16 = None
    slice_17 = torch.ops.aten.slice.Tensor(view_4, 2, 0, 25)
    view_5 = torch.ops.aten.view.default(slice_17, [1, 2, 5, 5]);  slice_17 = None
    gt = torch.ops.aten.gt.Scalar(view_5, 0.5);  view_5 = None
    slice_18 = torch.ops.aten.slice.Tensor(view_4, 2, 25, 50)
    view_6 = torch.ops.aten.view.default(slice_18, [1, 2, 5, 5]);  slice_18 = None
    gt_1 = torch.ops.aten.gt.Scalar(view_6, 0.5);  view_6 = None
    slice_19 = torch.ops.aten.slice.Tensor(view_4, 2, 50, 55)
    ge = torch.ops.aten.ge.Scalar(slice_19, 0.999);  slice_19 = None
    bitwise_not = torch.ops.aten.bitwise_not.default(gt)
    sum_2 = torch.ops.aten.sum.dim_IntList(bitwise_not, [-1]);  bitwise_not = None
    _tensor_constant1 = self._tensor_constant1
    expand = torch.ops.aten.expand.default(_tensor_constant1, [1, 2, -1, -1]);  _tensor_constant1 = None
    gather = torch.ops.aten.gather.default(gt, -1, expand);  expand = None
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(gather);  gather = None
    any_1 = torch.ops.aten.any.dim(gt_1, -1, True)
    bitwise_not_2 = torch.ops.aten.bitwise_not.default(any_1);  any_1 = None
    bitwise_or = torch.ops.aten.bitwise_or.Tensor(gt_1, bitwise_not_2);  bitwise_not_2 = None
    bitwise_and = torch.ops.aten.bitwise_and.Tensor(bitwise_not_1, bitwise_or);  bitwise_not_1 = bitwise_or = None
    any_2 = torch.ops.aten.any.dim(bitwise_and, -1);  bitwise_and = None
    eq = torch.ops.aten.eq.Scalar(sum_2, 1)
    bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(ge, eq);  eq = None
    bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_1, any_2);  bitwise_and_1 = any_2 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(ge, 3)
    bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_2, gt_1);  unsqueeze_2 = gt_1 = None
    _tensor_constant2 = self._tensor_constant2
    expand_1 = torch.ops.aten.expand.default(_tensor_constant2, [1, 2, -1, -1]);  _tensor_constant2 = None
    gather_1 = torch.ops.aten.gather.default(bitwise_and_3, -1, expand_1);  bitwise_and_3 = expand_1 = None
    bitwise_or_1 = torch.ops.aten.bitwise_or.Tensor(gt, gather_1);  gt = gather_1 = None
    bitwise_not_3 = torch.ops.aten.bitwise_not.default(bitwise_or_1)
    sum_3 = torch.ops.aten.sum.dim_IntList(bitwise_not_3, [-1]);  bitwise_not_3 = None
    eq_1 = torch.ops.aten.eq.Scalar(sum_3, 0)
    any_3 = torch.ops.aten.any.dims(eq_1, [1, 2]);  eq_1 = None
    eq_2 = torch.ops.aten.eq.Scalar(sum_3, 0)
    sum_4 = torch.ops.aten.sum.dim_IntList(eq_2, [-1]);  eq_2 = None
    mul_6 = torch.ops.aten.mul.Tensor(sum_4, 2);  sum_4 = None
    all_1 = torch.ops.aten.all.dim(bitwise_or_1, -2)
    sum_5 = torch.ops.aten.sum.dim_IntList(all_1, [-1]);  all_1 = None
    mul_7 = torch.ops.aten.mul.Tensor(sum_5, 7);  sum_5 = None
    add_1 = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
    _tensor_constant1_1 = self._tensor_constant1
    expand_2 = torch.ops.aten.expand.default(_tensor_constant1_1, [1, 2, -1, -1]);  _tensor_constant1_1 = None
    gather_2 = torch.ops.aten.gather.default(bitwise_or_1, -1, expand_2);  bitwise_or_1 = expand_2 = None
    all_2 = torch.ops.aten.all.dim(gather_2, -2);  gather_2 = None
    sum_6 = torch.ops.aten.sum.dim_IntList(all_2, [-1]);  all_2 = None
    mul_8 = torch.ops.aten.mul.Tensor(sum_6, 10);  sum_6 = None
    add_2 = torch.ops.aten.add.Tensor(add_1, mul_8);  add_1 = mul_8 = None
    select = torch.ops.aten.select.int(view_4, 2, 60);  view_4 = None
    mul_9 = torch.ops.aten.mul.Tensor(select, 7);  select = None
    round_3 = torch.ops.aten.round.default(mul_9);  mul_9 = None
    _to_copy = torch.ops.aten._to_copy.default(round_3, dtype = torch.int64);  round_3 = None
    clamp = torch.ops.aten.clamp.default(_to_copy, 0, 7);  _to_copy = None
    _tensor_constant3 = self._tensor_constant3
    index = torch.ops.aten.index.Tensor(_tensor_constant3, [clamp]);  _tensor_constant3 = clamp = None
    _to_copy_1 = torch.ops.aten._to_copy.default(sum_2, dtype = torch.float32);  sum_2 = None
    div_2 = torch.ops.aten.div.Tensor(_to_copy_1, 5);  _to_copy_1 = None
    _to_copy_2 = torch.ops.aten._to_copy.default(ge, dtype = torch.float32);  ge = None
    _to_copy_3 = torch.ops.aten._to_copy.default(sum_3, dtype = torch.float32);  sum_3 = None
    div_3 = torch.ops.aten.div.Tensor(_to_copy_3, 5);  _to_copy_3 = None
    _to_copy_4 = torch.ops.aten._to_copy.default(bitwise_and_2, dtype = torch.float32);  bitwise_and_2 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(add_2, 2);  add_2 = None
    _to_copy_5 = torch.ops.aten._to_copy.default(unsqueeze_3, dtype = torch.float32);  unsqueeze_3 = None
    div_4 = torch.ops.aten.div.Tensor(_to_copy_5, 95);  _to_copy_5 = None
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(index, 2);  index = None
    div_5 = torch.ops.aten.div.Tensor(unsqueeze_4, 14);  unsqueeze_4 = None
    cat_4 = torch.ops.aten.cat.default([div_2, _to_copy_2, div_3, _to_copy_4, div_4, div_5], -1);  div_2 = _to_copy_2 = div_3 = _to_copy_4 = div_4 = div_5 = None
    view_7 = torch.ops.aten.view.default(cat_4, [1, 44]);  cat_4 = None
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(any_3, 1);  any_3 = None
    _to_copy_6 = torch.ops.aten._to_copy.default(unsqueeze_5, dtype = torch.float32);  unsqueeze_5 = None
    cat_5 = torch.ops.aten.cat.default([view_7, _to_copy_6], -1);  view_7 = _to_copy_6 = None
    slice_20 = torch.ops.aten.slice.Tensor(x_1, 1, 168, 169)
    cat_6 = torch.ops.aten.cat.default([cat_3, cat_5, slice_20], 1);  cat_3 = cat_5 = slice_20 = None
    ones = torch.ops.aten.ones.default([1, 300], dtype = torch.bool, device = device(type='cpu'), pin_memory = False)
    slice_21 = torch.ops.aten.slice.Tensor(cat_6, 1, 0, 50)
    view_8 = torch.ops.aten.view.default(slice_21, [-1, 10, 5]);  slice_21 = None
    _tensor_constant4 = self._tensor_constant4
    expand_3 = torch.ops.aten.expand.default(_tensor_constant4, [1, -1, -1]);  _tensor_constant4 = None
    cat_7 = torch.ops.aten.cat.default([view_8, expand_3], -1);  expand_3 = None
    view_9 = torch.ops.aten.view.default(cat_7, [10, 6]);  cat_7 = None
    _param_constant0 = self._param_constant0
    t = torch.ops.aten.t.default(_param_constant0);  _param_constant0 = None
    _param_constant1 = self._param_constant1
    addmm = torch.ops.aten.addmm.default(_param_constant1, view_9, t);  _param_constant1 = view_9 = t = None
    view_10 = torch.ops.aten.view.default(addmm, [1, 10, 64]);  addmm = None
    silu = torch.ops.aten.silu.default(view_10);  view_10 = None
    view_11 = torch.ops.aten.view.default(silu, [10, 64]);  silu = None
    _param_constant2 = self._param_constant2
    t_1 = torch.ops.aten.t.default(_param_constant2);  _param_constant2 = None
    _param_constant3 = self._param_constant3
    addmm_1 = torch.ops.aten.addmm.default(_param_constant3, view_11, t_1);  _param_constant3 = view_11 = t_1 = None
    view_12 = torch.ops.aten.view.default(addmm_1, [1, 10, 64]);  addmm_1 = None
    sum_7 = torch.ops.aten.sum.dim_IntList(view_8, [-1], True);  view_8 = None
    gt_2 = torch.ops.aten.gt.Scalar(sum_7, 0);  sum_7 = None
    mul_10 = torch.ops.aten.mul.Tensor(view_12, gt_2);  gt_2 = None
    sum_8 = torch.ops.aten.sum.dim_IntList(mul_10, [1]);  mul_10 = None
    div_6 = torch.ops.aten.div.Tensor(sum_8, 5);  sum_8 = None
    slice_22 = torch.ops.aten.slice.Tensor(cat_6, 1, 50, 280)
    cat_8 = torch.ops.aten.cat.default([slice_22, div_6], 1);  slice_22 = div_6 = None
    _param_constant4 = self._param_constant4
    t_2 = torch.ops.aten.t.default(_param_constant4);  _param_constant4 = None
    _param_constant5 = self._param_constant5
    addmm_2 = torch.ops.aten.addmm.default(_param_constant5, cat_8, t_2);  _param_constant5 = cat_8 = t_2 = None
    slice_23 = torch.ops.aten.slice.Tensor(cat_6, 1, 280, 9223372036854775807)
    _param_constant6 = self._param_constant6
    t_3 = torch.ops.aten.t.default(_param_constant6);  _param_constant6 = None
    mm = torch.ops.aten.mm.default(slice_23, t_3);  slice_23 = t_3 = None
    add_3 = torch.ops.aten.add.Tensor(addmm_2, mm);  addmm_2 = mm = None
    _param_constant7 = self._param_constant7
    _param_constant8 = self._param_constant8
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_3, [256], _param_constant7, _param_constant8, 1e-05);  _param_constant7 = _param_constant8 = None
    getitem = native_layer_norm[0]
    getitem_1 = native_layer_norm[1];  getitem_1 = None
    getitem_2 = native_layer_norm[2];  native_layer_norm = getitem_2 = None
    _param_constant9 = self._param_constant9
    t_4 = torch.ops.aten.t.default(_param_constant9);  _param_constant9 = None
    _param_constant10 = self._param_constant10
    addmm_3 = torch.ops.aten.addmm.default(_param_constant10, getitem, t_4);  _param_constant10 = getitem = t_4 = None
    silu_1 = torch.ops.aten.silu.default(addmm_3);  addmm_3 = None
    _param_constant11 = self._param_constant11
    t_5 = torch.ops.aten.t.default(_param_constant11);  _param_constant11 = None
    _param_constant12 = self._param_constant12
    addmm_4 = torch.ops.aten.addmm.default(_param_constant12, silu_1, t_5);  _param_constant12 = silu_1 = t_5 = None
    add_4 = torch.ops.aten.add.Tensor(add_3, addmm_4);  add_3 = addmm_4 = None
    _param_constant13 = self._param_constant13
    _param_constant14 = self._param_constant14
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(add_4, [256], _param_constant13, _param_constant14, 1e-05);  _param_constant13 = _param_constant14 = None
    getitem_3 = native_layer_norm_1[0]
    getitem_4 = native_layer_norm_1[1];  getitem_4 = None
    getitem_5 = native_layer_norm_1[2];  native_layer_norm_1 = getitem_5 = None
    _param_constant15 = self._param_constant15
    t_6 = torch.ops.aten.t.default(_param_constant15);  _param_constant15 = None
    _param_constant16 = self._param_constant16
    addmm_5 = torch.ops.aten.addmm.default(_param_constant16, getitem_3, t_6);  _param_constant16 = getitem_3 = t_6 = None
    silu_2 = torch.ops.aten.silu.default(addmm_5);  addmm_5 = None
    _param_constant17 = self._param_constant17
    t_7 = torch.ops.aten.t.default(_param_constant17);  _param_constant17 = None
    _param_constant18 = self._param_constant18
    addmm_6 = torch.ops.aten.addmm.default(_param_constant18, silu_2, t_7);  _param_constant18 = silu_2 = t_7 = None
    add_5 = torch.ops.aten.add.Tensor(add_4, addmm_6);  add_4 = addmm_6 = None
    _param_constant19 = self._param_constant19
    _param_constant20 = self._param_constant20
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_5, [256], _param_constant19, _param_constant20, 1e-05);  _param_constant19 = _param_constant20 = None
    getitem_6 = native_layer_norm_2[0]
    getitem_7 = native_layer_norm_2[1];  getitem_7 = None
    getitem_8 = native_layer_norm_2[2];  native_layer_norm_2 = getitem_8 = None
    _param_constant21 = self._param_constant21
    t_8 = torch.ops.aten.t.default(_param_constant21);  _param_constant21 = None
    _param_constant22 = self._param_constant22
    addmm_7 = torch.ops.aten.addmm.default(_param_constant22, getitem_6, t_8);  _param_constant22 = getitem_6 = t_8 = None
    silu_3 = torch.ops.aten.silu.default(addmm_7);  addmm_7 = None
    _param_constant23 = self._param_constant23
    t_9 = torch.ops.aten.t.default(_param_constant23);  _param_constant23 = None
    _param_constant24 = self._param_constant24
    addmm_8 = torch.ops.aten.addmm.default(_param_constant24, silu_3, t_9);  _param_constant24 = silu_3 = t_9 = None
    add_6 = torch.ops.aten.add.Tensor(add_5, addmm_8);  add_5 = addmm_8 = None
    _param_constant25 = self._param_constant25
    _param_constant26 = self._param_constant26
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(add_6, [256], _param_constant25, _param_constant26, 1e-05);  _param_constant25 = _param_constant26 = None
    getitem_9 = native_layer_norm_3[0]
    getitem_10 = native_layer_norm_3[1];  getitem_10 = None
    getitem_11 = native_layer_norm_3[2];  native_layer_norm_3 = getitem_11 = None
    _param_constant27 = self._param_constant27
    t_10 = torch.ops.aten.t.default(_param_constant27);  _param_constant27 = None
    _param_constant28 = self._param_constant28
    addmm_9 = torch.ops.aten.addmm.default(_param_constant28, getitem_9, t_10);  _param_constant28 = getitem_9 = t_10 = None
    silu_4 = torch.ops.aten.silu.default(addmm_9);  addmm_9 = None
    _param_constant29 = self._param_constant29
    t_11 = torch.ops.aten.t.default(_param_constant29);  _param_constant29 = None
    _param_constant30 = self._param_constant30
    addmm_10 = torch.ops.aten.addmm.default(_param_constant30, silu_4, t_11);  _param_constant30 = silu_4 = t_11 = None
    add_7 = torch.ops.aten.add.Tensor(add_6, addmm_10);  add_6 = addmm_10 = None
    _param_constant31 = self._param_constant31
    _param_constant32 = self._param_constant32
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_7, [256], _param_constant31, _param_constant32, 1e-05);  _param_constant31 = _param_constant32 = None
    getitem_12 = native_layer_norm_4[0]
    getitem_13 = native_layer_norm_4[1];  getitem_13 = None
    getitem_14 = native_layer_norm_4[2];  native_layer_norm_4 = getitem_14 = None
    _param_constant33 = self._param_constant33
    t_12 = torch.ops.aten.t.default(_param_constant33);  _param_constant33 = None
    _param_constant34 = self._param_constant34
    addmm_11 = torch.ops.aten.addmm.default(_param_constant34, getitem_12, t_12);  _param_constant34 = getitem_12 = t_12 = None
    silu_5 = torch.ops.aten.silu.default(addmm_11);  addmm_11 = None
    _param_constant35 = self._param_constant35
    t_13 = torch.ops.aten.t.default(_param_constant35);  _param_constant35 = None
    _param_constant36 = self._param_constant36
    addmm_12 = torch.ops.aten.addmm.default(_param_constant36, silu_5, t_13);  _param_constant36 = silu_5 = t_13 = None
    add_8 = torch.ops.aten.add.Tensor(add_7, addmm_12);  add_7 = addmm_12 = None
    _param_constant37 = self._param_constant37
    _param_constant38 = self._param_constant38
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(add_8, [256], _param_constant37, _param_constant38, 1e-05);  add_8 = _param_constant37 = _param_constant38 = None
    getitem_15 = native_layer_norm_5[0]
    getitem_16 = native_layer_norm_5[1];  getitem_16 = None
    getitem_17 = native_layer_norm_5[2];  native_layer_norm_5 = getitem_17 = None
    _param_constant39 = self._param_constant39
    t_14 = torch.ops.aten.t.default(_param_constant39);  _param_constant39 = None
    _param_constant40 = self._param_constant40
    addmm_13 = torch.ops.aten.addmm.default(_param_constant40, getitem_15, t_14);  _param_constant40 = t_14 = None
    view_13 = torch.ops.aten.view.default(addmm_13, [-1, 3, 34]);  addmm_13 = None
    select_1 = torch.ops.aten.select.int(view_13, 1, 0);  view_13 = None
    _param_constant41 = self._param_constant41
    t_15 = torch.ops.aten.t.default(_param_constant41);  _param_constant41 = None
    _param_constant42 = self._param_constant42
    addmm_14 = torch.ops.aten.addmm.default(_param_constant42, getitem_15, t_15);  _param_constant42 = t_15 = None
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(addmm_14, 1);  addmm_14 = None
    expand_4 = torch.ops.aten.expand.default(unsqueeze_6, [-1, 10, -1]);  unsqueeze_6 = None
    cat_9 = torch.ops.aten.cat.default([view_12, expand_4], 2);  view_12 = expand_4 = None
    view_14 = torch.ops.aten.view.default(cat_9, [10, 160]);  cat_9 = None
    _param_constant43 = self._param_constant43
    t_16 = torch.ops.aten.t.default(_param_constant43);  _param_constant43 = None
    _param_constant44 = self._param_constant44
    addmm_15 = torch.ops.aten.addmm.default(_param_constant44, view_14, t_16);  _param_constant44 = view_14 = t_16 = None
    view_15 = torch.ops.aten.view.default(addmm_15, [1, 10, 96]);  addmm_15 = None
    silu_6 = torch.ops.aten.silu.default(view_15);  view_15 = None
    view_16 = torch.ops.aten.view.default(silu_6, [10, 96]);  silu_6 = None
    _param_constant45 = self._param_constant45
    t_17 = torch.ops.aten.t.default(_param_constant45);  _param_constant45 = None
    _param_constant46 = self._param_constant46
    addmm_16 = torch.ops.aten.addmm.default(_param_constant46, view_16, t_17);  _param_constant46 = view_16 = t_17 = None
    view_17 = torch.ops.aten.view.default(addmm_16, [1, 10, 30]);  addmm_16 = None
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(select_1, 1)
    slice_24 = torch.ops.aten.slice.Tensor(unsqueeze_7, 2, 0, 30);  unsqueeze_7 = None
    add_9 = torch.ops.aten.add.Tensor(view_17, slice_24);  view_17 = slice_24 = None
    view_18 = torch.ops.aten.view.default(add_9, [1, 300]);  add_9 = None
    slice_25 = torch.ops.aten.slice.Tensor(cat_6, 1, 0, 50)
    mul_11 = torch.ops.aten.mul.Tensor(slice_25, 4);  slice_25 = None
    view_19 = torch.ops.aten.view.default(mul_11, [-1, 10, 5, 1]);  mul_11 = None
    round_4 = torch.ops.aten.round.default(view_19);  view_19 = None
    slice_26 = torch.ops.aten.slice.Tensor(cat_6, 1, 89, 114)
    mul_12 = torch.ops.aten.mul.Tensor(slice_26, 5);  slice_26 = None
    view_20 = torch.ops.aten.view.default(mul_12, [-1, 5, 5]);  mul_12 = None
    sum_9 = torch.ops.aten.sum.dim_IntList(view_20, [-1]);  view_20 = None
    round_5 = torch.ops.aten.round.default(sum_9);  sum_9 = None
    arange = torch.ops.aten.arange.default(6, device = device(type='cpu'), pin_memory = False)
    constant_pad_nd = torch.ops.aten.constant_pad_nd.default(round_5, [1, 0], 0.0);  round_5 = None
    sub = torch.ops.aten.sub.Tensor(arange, constant_pad_nd);  constant_pad_nd = None
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(sub, 1);  sub = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_8, 2);  unsqueeze_8 = None
    sub_1 = torch.ops.aten.sub.Tensor(unsqueeze_9, round_4);  unsqueeze_9 = None
    arange_1 = torch.ops.aten.arange.default(10, device = device(type='cpu'), pin_memory = False)
    eq_3 = torch.ops.aten.eq.Scalar(arange_1, 0);  arange_1 = None
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(eq_3, 0);  eq_3 = None
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, 2);  unsqueeze_10 = None
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(unsqueeze_11, 3);  unsqueeze_11 = None
    select_2 = torch.ops.aten.select.int(cat_6, 1, 60)
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(select_2, 1);  select_2 = None
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(unsqueeze_13, 2);  unsqueeze_13 = None
    unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, 3);  unsqueeze_14 = None
    mul_13 = torch.ops.aten.mul.Tensor(unsqueeze_12, unsqueeze_15);  unsqueeze_12 = unsqueeze_15 = None
    expand_5 = torch.ops.aten.expand.default(round_4, [1, 10, 5, 6]);  round_4 = None
    neg = torch.ops.aten.neg.default(sub_1)
    relu = torch.ops.aten.relu.default(neg);  neg = None
    eq_4 = torch.ops.aten.eq.Scalar(sub_1, 0);  sub_1 = None
    gt_3 = torch.ops.aten.gt.Scalar(arange, 0)
    bitwise_and_4 = torch.ops.aten.bitwise_and.Tensor(eq_4, gt_3);  eq_4 = gt_3 = None
    eq_5 = torch.ops.aten.eq.Scalar(arange, 0);  arange = None
    expand_6 = torch.ops.aten.expand.default(eq_5, [1, 10, 5, 6]);  eq_5 = None
    expand_7 = torch.ops.aten.expand.default(mul_13, [1, 10, 5, 6]);  mul_13 = None
    stack = torch.ops.aten.stack.default([expand_5, relu, bitwise_and_4, expand_6, expand_7], -1);  expand_5 = relu = bitwise_and_4 = expand_6 = expand_7 = None
    view_21 = torch.ops.aten.view.default(stack, [1, 300, 5]);  stack = None
    view_22 = torch.ops.aten.view.default(view_21, [300, 5]);  view_21 = None
    _param_constant47 = self._param_constant47
    mv = torch.ops.aten.mv.default(view_22, _param_constant47);  view_22 = _param_constant47 = None
    _unsafe_view = torch.ops.aten._unsafe_view.default(mv, [1, 300]);  mv = None
    add_10 = torch.ops.aten.add.Tensor(view_18, _unsafe_view);  view_18 = _unsafe_view = None
    _param_constant48 = self._param_constant48
    t_18 = torch.ops.aten.t.default(_param_constant48);  _param_constant48 = None
    _param_constant49 = self._param_constant49
    addmm_17 = torch.ops.aten.addmm.default(_param_constant49, getitem_15, t_18);  _param_constant49 = t_18 = None
    slice_27 = torch.ops.aten.slice.Tensor(addmm_17, 1, 0, 2);  addmm_17 = None
    slice_28 = torch.ops.aten.slice.Tensor(select_1, 1, 30, 32);  select_1 = None
    add_11 = torch.ops.aten.add.Tensor(slice_27, slice_28);  slice_27 = slice_28 = None
    _param_constant50 = self._param_constant50
    t_19 = torch.ops.aten.t.default(_param_constant50);  _param_constant50 = None
    _param_constant51 = self._param_constant51
    addmm_18 = torch.ops.aten.addmm.default(_param_constant51, getitem_15, t_19);  _param_constant51 = getitem_15 = t_19 = None
    silu_7 = torch.ops.aten.silu.default(addmm_18);  addmm_18 = None
    _param_constant52 = self._param_constant52
    _param_constant53 = self._param_constant53
    native_layer_norm_6 = torch.ops.aten.native_layer_norm.default(silu_7, [128], _param_constant52, _param_constant53, 1e-05);  _param_constant52 = _param_constant53 = None
    getitem_18 = native_layer_norm_6[0]
    getitem_19 = native_layer_norm_6[1];  getitem_19 = None
    getitem_20 = native_layer_norm_6[2];  native_layer_norm_6 = getitem_20 = None
    _param_constant54 = self._param_constant54
    t_20 = torch.ops.aten.t.default(_param_constant54);  _param_constant54 = None
    _param_constant55 = self._param_constant55
    addmm_19 = torch.ops.aten.addmm.default(_param_constant55, getitem_18, t_20);  _param_constant55 = getitem_18 = t_20 = None
    silu_8 = torch.ops.aten.silu.default(addmm_19);  addmm_19 = None
    _param_constant56 = self._param_constant56
    t_21 = torch.ops.aten.t.default(_param_constant56);  _param_constant56 = None
    _param_constant57 = self._param_constant57
    addmm_20 = torch.ops.aten.addmm.default(_param_constant57, silu_8, t_21);  _param_constant57 = silu_8 = t_21 = None
    add_12 = torch.ops.aten.add.Tensor(silu_7, addmm_20);  silu_7 = addmm_20 = None
    _param_constant58 = self._param_constant58
    _param_constant59 = self._param_constant59
    native_layer_norm_7 = torch.ops.aten.native_layer_norm.default(add_12, [128], _param_constant58, _param_constant59, 1e-05);  _param_constant58 = _param_constant59 = None
    getitem_21 = native_layer_norm_7[0]
    getitem_22 = native_layer_norm_7[1];  getitem_22 = None
    getitem_23 = native_layer_norm_7[2];  native_layer_norm_7 = getitem_23 = None
    _param_constant60 = self._param_constant60
    t_22 = torch.ops.aten.t.default(_param_constant60);  _param_constant60 = None
    _param_constant61 = self._param_constant61
    addmm_21 = torch.ops.aten.addmm.default(_param_constant61, getitem_21, t_22);  _param_constant61 = getitem_21 = t_22 = None
    silu_9 = torch.ops.aten.silu.default(addmm_21);  addmm_21 = None
    _param_constant62 = self._param_constant62
    t_23 = torch.ops.aten.t.default(_param_constant62);  _param_constant62 = None
    _param_constant63 = self._param_constant63
    addmm_22 = torch.ops.aten.addmm.default(_param_constant63, silu_9, t_23);  _param_constant63 = silu_9 = t_23 = None
    add_13 = torch.ops.aten.add.Tensor(add_12, addmm_22);  add_12 = addmm_22 = None
    _param_constant64 = self._param_constant64
    _param_constant65 = self._param_constant65
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(add_13, [128], _param_constant64, _param_constant65, 1e-05);  add_13 = _param_constant64 = _param_constant65 = None
    getitem_24 = native_layer_norm_8[0]
    getitem_25 = native_layer_norm_8[1];  getitem_25 = None
    getitem_26 = native_layer_norm_8[2];  native_layer_norm_8 = getitem_26 = None
    slice_29 = torch.ops.aten.slice.Tensor(cat_6, 1, -1, 9223372036854775807)
    gt_4 = torch.ops.aten.gt.Scalar(slice_29, 0);  slice_29 = None
    _param_constant66 = self._param_constant66
    t_24 = torch.ops.aten.t.default(_param_constant66);  _param_constant66 = None
    _param_constant67 = self._param_constant67
    addmm_23 = torch.ops.aten.addmm.default(_param_constant67, getitem_24, t_24);  _param_constant67 = t_24 = None
    _param_constant68 = self._param_constant68
    t_25 = torch.ops.aten.t.default(_param_constant68);  _param_constant68 = None
    _param_constant69 = self._param_constant69
    addmm_24 = torch.ops.aten.addmm.default(_param_constant69, getitem_24, t_25);  _param_constant69 = getitem_24 = t_25 = None
    where = torch.ops.aten.where.self(gt_4, addmm_23, addmm_24);  gt_4 = addmm_23 = addmm_24 = None
    mean = torch.ops.aten.mean.dim(add_11, [1], True)
    sub_2 = torch.ops.aten.sub.Tensor(mean, 4);  mean = None
    cat_10 = torch.ops.aten.cat.default([add_11, sub_2], 1);  add_11 = sub_2 = None
    add_14 = torch.ops.aten.add.Tensor(cat_10, where);  cat_10 = where = None
    constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(add_14, [0, 1], 0.0);  add_14 = None
    slice_30 = torch.ops.aten.slice.Tensor(cat_6, 1, 64, 172)
    view_23 = torch.ops.aten.view.default(slice_30, [1, 2, 54]);  slice_30 = None
    slice_31 = torch.ops.aten.slice.Tensor(view_23, 2, 0, 25)
    expand_8 = torch.ops.aten.expand.default(slice_31, [1, 2, 25]);  slice_31 = None
    view_24 = torch.ops.aten.view.default(expand_8, [1, 2, 25]);  expand_8 = None
    _tensor_constant5 = self._tensor_constant5
    expand_9 = torch.ops.aten.expand.default(_tensor_constant5, [1, 25, 150]);  _tensor_constant5 = None
    view_25 = torch.ops.aten.view.default(expand_9, [1, 25, 150]);  expand_9 = None
    bmm = torch.ops.aten.bmm.default(view_24, view_25);  view_24 = view_25 = None
    view_26 = torch.ops.aten.view.default(bmm, [1, 2, 150]);  bmm = None
    view_27 = torch.ops.aten.view.default(view_26, [1, 2, 5, 5, 6]);  view_26 = None
    slice_32 = torch.ops.aten.slice.Tensor(view_23, 2, 25, 50)
    view_28 = torch.ops.aten.view.default(slice_32, [1, 2, 5, 5]);  slice_32 = None
    transpose = torch.ops.aten.transpose.int(view_28, 2, 3);  view_28 = None
    mul_14 = torch.ops.aten.mul.Tensor(transpose, 5);  transpose = None
    sum_10 = torch.ops.aten.sum.dim_IntList(mul_14, [2])
    _tensor_constant0_1 = self._tensor_constant0
    sub_3 = torch.ops.aten.sub.Tensor(_tensor_constant0_1, sum_10);  _tensor_constant0_1 = sum_10 = None
    unsqueeze_16 = torch.ops.aten.unsqueeze.default(sub_3, 2)
    eq_6 = torch.ops.aten.eq.Scalar(unsqueeze_16, 0);  unsqueeze_16 = None
    gt_5 = torch.ops.aten.gt.Scalar(mul_14, 0)
    bitwise_and_5 = torch.ops.aten.bitwise_and.Tensor(eq_6, gt_5);  eq_6 = gt_5 = None
    slice_33 = torch.ops.aten.slice.Tensor(view_27, 4, 3, 9223372036854775807)
    eq_7 = torch.ops.aten.eq.Scalar(slice_33, 4);  slice_33 = None
    _to_copy_7 = torch.ops.aten._to_copy.default(eq_7, dtype = torch.float32);  eq_7 = None
    unsqueeze_17 = torch.ops.aten.unsqueeze.default(mul_14, -1);  mul_14 = None
    unsqueeze_18 = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1)
    cat_11 = torch.ops.aten.cat.default([view_27, _to_copy_7, unsqueeze_17, unsqueeze_18], -1);  view_27 = unsqueeze_17 = unsqueeze_18 = None
    sum_11 = torch.ops.aten.sum.dim_IntList(cat_11, [2, 3])
    unsqueeze_19 = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1);  bitwise_and_5 = None
    mul_15 = torch.ops.aten.mul.Tensor(unsqueeze_19, _to_copy_7);  unsqueeze_19 = _to_copy_7 = None
    sum_12 = torch.ops.aten.sum.dim_IntList(mul_15, [2, 3]);  mul_15 = None
    div_7 = torch.ops.aten.div.Tensor(sum_11, 5);  sum_11 = None
    slice_34 = torch.ops.aten.slice.Tensor(view_23, 2, 50, 53)
    cat_12 = torch.ops.aten.cat.default([div_7, sum_12, slice_34], -1);  div_7 = sum_12 = slice_34 = None
    view_29 = torch.ops.aten.view.default(cat_12, [2, 17]);  cat_12 = None
    _param_constant70 = self._param_constant70
    t_26 = torch.ops.aten.t.default(_param_constant70);  _param_constant70 = None
    _param_constant71 = self._param_constant71
    addmm_25 = torch.ops.aten.addmm.default(_param_constant71, view_29, t_26);  _param_constant71 = view_29 = t_26 = None
    view_30 = torch.ops.aten.view.default(addmm_25, [1, 2, 32]);  addmm_25 = None
    silu_10 = torch.ops.aten.silu.default(view_30);  view_30 = None
    view_31 = torch.ops.aten.view.default(silu_10, [2, 32]);  silu_10 = None
    _param_constant72 = self._param_constant72
    t_27 = torch.ops.aten.t.default(_param_constant72);  _param_constant72 = None
    _param_constant73 = self._param_constant73
    addmm_26 = torch.ops.aten.addmm.default(_param_constant73, view_31, t_27);  _param_constant73 = view_31 = t_27 = None
    view_32 = torch.ops.aten.view.default(addmm_26, [1, 2, 1]);  addmm_26 = None
    squeeze = torch.ops.aten.squeeze.dim(view_32, -1);  view_32 = None
    view_33 = torch.ops.aten.view.default(cat_11, [50, 11]);  cat_11 = None
    _param_constant74 = self._param_constant74
    t_28 = torch.ops.aten.t.default(_param_constant74);  _param_constant74 = None
    _param_constant75 = self._param_constant75
    addmm_27 = torch.ops.aten.addmm.default(_param_constant75, view_33, t_28);  _param_constant75 = view_33 = t_28 = None
    view_34 = torch.ops.aten.view.default(addmm_27, [1, 2, 5, 5, 32]);  addmm_27 = None
    silu_11 = torch.ops.aten.silu.default(view_34);  view_34 = None
    view_35 = torch.ops.aten.view.default(silu_11, [50, 32]);  silu_11 = None
    _param_constant76 = self._param_constant76
    t_29 = torch.ops.aten.t.default(_param_constant76);  _param_constant76 = None
    _param_constant77 = self._param_constant77
    addmm_28 = torch.ops.aten.addmm.default(_param_constant77, view_35, t_29);  _param_constant77 = view_35 = t_29 = None
    view_36 = torch.ops.aten.view.default(addmm_28, [1, 2, 5, 5, 3]);  addmm_28 = None
    unbind = torch.ops.aten.unbind.int(view_36, -1);  view_36 = None
    getitem_27 = unbind[0]
    getitem_28 = unbind[1]
    getitem_29 = unbind[2];  unbind = None
    slice_35 = torch.ops.aten.slice.Tensor(cat_6, 1, 0, 50);  cat_6 = None
    view_37 = torch.ops.aten.view.default(slice_35, [1, 10, 5, 1]);  slice_35 = None
    mul_16 = torch.ops.aten.mul.Tensor(view_37, 4);  view_37 = None
    select_3 = torch.ops.aten.select.int(sub_3, 1, 0);  sub_3 = None
    unsqueeze_20 = torch.ops.aten.unsqueeze.default(select_3, 1);  select_3 = None
    unsqueeze_21 = torch.ops.aten.unsqueeze.default(unsqueeze_20, 2);  unsqueeze_20 = None
    sub_4 = torch.ops.aten.sub.Tensor(unsqueeze_21, mul_16);  unsqueeze_21 = None
    select_4 = torch.ops.aten.select.int(getitem_27, 1, 0);  getitem_27 = None
    unsqueeze_22 = torch.ops.aten.unsqueeze.default(select_4, 1);  select_4 = None
    le = torch.ops.aten.le.Scalar(sub_4, 0)
    select_5 = torch.ops.aten.select.int(getitem_28, 1, 0);  getitem_28 = None
    unsqueeze_23 = torch.ops.aten.unsqueeze.default(select_5, 1);  select_5 = None
    mul_17 = torch.ops.aten.mul.Tensor(le, unsqueeze_23);  le = unsqueeze_23 = None
    add_15 = torch.ops.aten.add.Tensor(unsqueeze_22, mul_17);  unsqueeze_22 = mul_17 = None
    select_6 = torch.ops.aten.select.int(getitem_29, 1, 1);  getitem_29 = None
    unsqueeze_24 = torch.ops.aten.unsqueeze.default(select_6, 1);  select_6 = None
    add_16 = torch.ops.aten.add.Tensor(add_15, unsqueeze_24);  add_15 = unsqueeze_24 = None
    neg_1 = torch.ops.aten.neg.default(sub_4);  sub_4 = None
    relu_1 = torch.ops.aten.relu.default(neg_1);  neg_1 = None
    _param_constant78 = self._param_constant78
    select_7 = torch.ops.aten.select.int(_param_constant78, 0, 0);  _param_constant78 = None
    select_8 = torch.ops.aten.select.int(view_23, 1, 0);  view_23 = None
    select_9 = torch.ops.aten.select.int(select_8, 1, 51);  select_8 = None
    unsqueeze_25 = torch.ops.aten.unsqueeze.default(select_9, 1);  select_9 = None
    unsqueeze_26 = torch.ops.aten.unsqueeze.default(unsqueeze_25, 2);  unsqueeze_25 = None
    unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, 3);  unsqueeze_26 = None
    _param_constant78_1 = self._param_constant78
    select_10 = torch.ops.aten.select.int(_param_constant78_1, 0, 1);  _param_constant78_1 = None
    mul_18 = torch.ops.aten.mul.Tensor(unsqueeze_27, select_10);  unsqueeze_27 = select_10 = None
    add_17 = torch.ops.aten.add.Tensor(select_7, mul_18);  select_7 = mul_18 = None
    mul_19 = torch.ops.aten.mul.Tensor(mul_16, add_17);  mul_16 = None
    mul_20 = torch.ops.aten.mul.Tensor(add_17, relu_1);  add_17 = relu_1 = None
    add_18 = torch.ops.aten.add.Tensor(add_16, mul_20);  add_16 = mul_20 = None
    cat_13 = torch.ops.aten.cat.default([mul_19, add_18], -1);  mul_19 = add_18 = None
    view_38 = torch.ops.aten.view.default(cat_13, [1, 300]);  cat_13 = None
    add_19 = torch.ops.aten.add.Tensor(add_10, view_38);  add_10 = view_38 = None
    bitwise_not_4 = torch.ops.aten.bitwise_not.default(ones);  ones = None
    masked_fill = torch.ops.aten.masked_fill.Scalar(add_19, bitwise_not_4, -1000000000.0);  add_19 = bitwise_not_4 = None
    constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(squeeze, [0, 2], 0.0);  squeeze = None
    add_20 = torch.ops.aten.add.Tensor(constant_pad_nd_1, constant_pad_nd_2);  constant_pad_nd_1 = constant_pad_nd_2 = None
    _tensor_constant6 = self._tensor_constant6
    index_select = torch.ops.aten.index_select.default(masked_fill, 1, _tensor_constant6);  masked_fill = _tensor_constant6 = None
    select_11 = torch.ops.aten.select.int(add_20, 1, 0)
    select_12 = torch.ops.aten.select.int(add_20, 1, 2)
    select_13 = torch.ops.aten.select.int(add_20, 1, 1);  add_20 = None
    stack_1 = torch.ops.aten.stack.default([select_11, select_12, select_13], 1);  select_11 = select_12 = select_13 = None
    slice_36 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 154)
    view_39 = torch.ops.aten.view.default(slice_36, [1, 2, 62]);  slice_36 = None
    slice_37 = torch.ops.aten.slice.Tensor(view_39, 2, 0, 25)
    view_40 = torch.ops.aten.view.default(slice_37, [1, 2, 5, 5]);  slice_37 = None
    slice_38 = torch.ops.aten.slice.Tensor(view_39, 2, 25, 50)
    view_41 = torch.ops.aten.view.default(slice_38, [1, 2, 5, 5]);  slice_38 = None
    slice_39 = torch.ops.aten.slice.Tensor(view_39, 2, 50, 55)
    unsqueeze_28 = torch.ops.aten.unsqueeze.default(slice_39, 3);  slice_39 = None
    gt_6 = torch.ops.aten.gt.Scalar(unsqueeze_28, 0.999);  unsqueeze_28 = None
    mul_21 = torch.ops.aten.mul.Tensor(view_41, gt_6);  view_41 = gt_6 = None
    _tensor_constant7 = self._tensor_constant7
    expand_10 = torch.ops.aten.expand.default(_tensor_constant7, [1, 2, 5, 5]);  _tensor_constant7 = None
    gather_3 = torch.ops.aten.gather.default(mul_21, -1, expand_10);  mul_21 = expand_10 = None
    add_21 = torch.ops.aten.add.Tensor(view_40, gather_3)
    _tensor_constant8 = self._tensor_constant8
    mul_22 = torch.ops.aten.mul.Tensor(view_40, _tensor_constant8);  _tensor_constant8 = None
    sum_13 = torch.ops.aten.sum.dim_IntList(mul_22, [-1]);  mul_22 = None
    _to_copy_8 = torch.ops.aten._to_copy.default(sum_13, dtype = torch.int64);  sum_13 = None
    _tensor_constant9 = self._tensor_constant9
    index_1 = torch.ops.aten.index.Tensor(_tensor_constant9, [_to_copy_8]);  _tensor_constant9 = _to_copy_8 = None
    sum_14 = torch.ops.aten.sum.dim_IntList(index_1, [-1]);  index_1 = None
    _tensor_constant8_1 = self._tensor_constant8
    unsqueeze_29 = torch.ops.aten.unsqueeze.default(_tensor_constant8_1, 1);  _tensor_constant8_1 = None
    mul_23 = torch.ops.aten.mul.Tensor(add_21, unsqueeze_29);  unsqueeze_29 = None
    sum_15 = torch.ops.aten.sum.dim_IntList(mul_23, [-2]);  mul_23 = None
    _to_copy_9 = torch.ops.aten._to_copy.default(sum_15, dtype = torch.int64);  sum_15 = None
    _tensor_constant9_1 = self._tensor_constant9
    index_2 = torch.ops.aten.index.Tensor(_tensor_constant9_1, [_to_copy_9]);  _tensor_constant9_1 = _to_copy_9 = None
    select_14 = torch.ops.aten.select.int(index_2, 4, 0);  index_2 = None
    _tensor_constant8_2 = self._tensor_constant8
    unsqueeze_30 = torch.ops.aten.unsqueeze.default(_tensor_constant8_2, 1);  _tensor_constant8_2 = None
    mul_24 = torch.ops.aten.mul.Tensor(view_40, unsqueeze_30);  view_40 = unsqueeze_30 = None
    sum_16 = torch.ops.aten.sum.dim_IntList(mul_24, [-2]);  mul_24 = None
    _to_copy_10 = torch.ops.aten._to_copy.default(sum_16, dtype = torch.int64);  sum_16 = None
    _tensor_constant9_2 = self._tensor_constant9
    index_3 = torch.ops.aten.index.Tensor(_tensor_constant9_2, [_to_copy_10]);  _tensor_constant9_2 = _to_copy_10 = None
    select_15 = torch.ops.aten.select.int(index_3, 4, 1);  index_3 = None
    add_22 = torch.ops.aten.add.Tensor(select_14, select_15);  select_14 = select_15 = None
    transpose_1 = torch.ops.aten.transpose.int(add_22, 2, 3);  add_22 = None
    add_23 = torch.ops.aten.add.Tensor(sum_14, 1)
    gt_7 = torch.ops.aten.gt.Scalar(sum_14, 0)
    mul_25 = torch.ops.aten.mul.Tensor(add_23, gt_7);  add_23 = gt_7 = None
    add_24 = torch.ops.aten.add.Tensor(transpose_1, 1)
    gt_8 = torch.ops.aten.gt.Scalar(transpose_1, 0)
    mul_26 = torch.ops.aten.mul.Tensor(add_24, gt_8);  add_24 = gt_8 = None
    add_25 = torch.ops.aten.add.Tensor(mul_25, mul_26);  mul_25 = mul_26 = None
    add_26 = torch.ops.aten.add.Tensor(sum_14, transpose_1);  sum_14 = transpose_1 = None
    eq_8 = torch.ops.aten.eq.Scalar(add_26, 0);  add_26 = None
    add_27 = torch.ops.aten.add.Tensor(add_25, eq_8);  add_25 = eq_8 = None
    select_16 = torch.ops.aten.select.int(view_39, 2, 61)
    mul_27 = torch.ops.aten.mul.Tensor(select_16, 200);  select_16 = None
    select_17 = torch.ops.aten.select.int(view_39, 2, 60);  view_39 = None
    mul_28 = torch.ops.aten.mul.Tensor(select_17, 7);  select_17 = None
    round_6 = torch.ops.aten.round.default(mul_28);  mul_28 = None
    _to_copy_11 = torch.ops.aten._to_copy.default(round_6, dtype = torch.int64);  round_6 = None
    _tensor_constant10 = self._tensor_constant10
    index_4 = torch.ops.aten.index.Tensor(_tensor_constant10, [_to_copy_11]);  _tensor_constant10 = _to_copy_11 = None
    mul_29 = torch.ops.aten.mul.Tensor(gather_3, add_27);  gather_3 = None
    sum_17 = torch.ops.aten.sum.dim_IntList(mul_29, [2, 3]);  mul_29 = None
    add_28 = torch.ops.aten.add.Tensor(mul_27, sum_17);  mul_27 = sum_17 = None
    sub_5 = torch.ops.aten.sub.Tensor(add_28, index_4);  add_28 = index_4 = None
    clamp_min = torch.ops.aten.clamp_min.default(sub_5, 0);  sub_5 = None
    sum_18 = torch.ops.aten.sum.dim_IntList(add_21, [-1])
    sum_19 = torch.ops.aten.sum.dim_IntList(add_21, [-2])
    _tensor_constant11 = self._tensor_constant11
    expand_11 = torch.ops.aten.expand.default(_tensor_constant11, [1, 2, 5, 5]);  _tensor_constant11 = None
    gather_4 = torch.ops.aten.gather.default(add_21, -1, expand_11);  add_21 = expand_11 = None
    sum_20 = torch.ops.aten.sum.dim_IntList(gather_4, [-2])
    eq_9 = torch.ops.aten.eq.Scalar(sum_18, 5)
    sum_21 = torch.ops.aten.sum.dim_IntList(eq_9, [-1]);  eq_9 = None
    mul_30 = torch.ops.aten.mul.Tensor(sum_21, 2);  sum_21 = None
    eq_10 = torch.ops.aten.eq.Scalar(sum_19, 5)
    sum_22 = torch.ops.aten.sum.dim_IntList(eq_10, [-1]);  eq_10 = None
    mul_31 = torch.ops.aten.mul.Tensor(sum_22, 7);  sum_22 = None
    add_29 = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
    eq_11 = torch.ops.aten.eq.Scalar(sum_20, 5)
    sum_23 = torch.ops.aten.sum.dim_IntList(eq_11, [-1]);  eq_11 = None
    mul_32 = torch.ops.aten.mul.Tensor(sum_23, 10);  sum_23 = None
    add_30 = torch.ops.aten.add.Tensor(add_29, mul_32);  add_29 = mul_32 = None
    slice_40 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 154)
    view_42 = torch.ops.aten.view.default(slice_40, [1, 2, 62]);  slice_40 = None
    slice_41 = torch.ops.aten.slice.Tensor(view_42, 2, 25, 50)
    view_43 = torch.ops.aten.view.default(slice_41, [1, 2, 5, 5]);  slice_41 = None
    slice_42 = torch.ops.aten.slice.Tensor(view_42, 2, 50, 55)
    unsqueeze_31 = torch.ops.aten.unsqueeze.default(slice_42, 3);  slice_42 = None
    _tensor_constant12 = self._tensor_constant12
    mul_33 = torch.ops.aten.mul.Tensor(unsqueeze_31, _tensor_constant12);  unsqueeze_31 = _tensor_constant12 = None
    round_7 = torch.ops.aten.round.default(mul_33);  mul_33 = None
    _tensor_constant12_1 = self._tensor_constant12
    sub_6 = torch.ops.aten.sub.Tensor(_tensor_constant12_1, round_7);  _tensor_constant12_1 = round_7 = None
    slice_43 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    view_44 = torch.ops.aten.view.default(slice_43, [1, 6, 5]);  slice_43 = None
    mul_34 = torch.ops.aten.mul.Tensor(view_44, 20);  view_44 = None
    amax = torch.ops.aten.amax.default(mul_34, [1])
    unsqueeze_32 = torch.ops.aten.unsqueeze.default(amax, 1);  amax = None
    unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, 2);  unsqueeze_32 = None
    sum_24 = torch.ops.aten.sum.dim_IntList(mul_34, [1])
    unsqueeze_34 = torch.ops.aten.unsqueeze.default(sum_24, 1);  sum_24 = None
    unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, 2);  unsqueeze_34 = None
    sum_25 = torch.ops.aten.sum.dim_IntList(view_43, [-1], True)
    eq_12 = torch.ops.aten.eq.Scalar(sum_25, 0);  sum_25 = None
    add_31 = torch.ops.aten.add.Tensor(view_43, eq_12);  eq_12 = None
    rsub_2 = torch.ops.aten.rsub.Scalar(gather_4, 1)
    mul_35 = torch.ops.aten.mul.Tensor(add_31, rsub_2);  add_31 = rsub_2 = None
    _tensor_constant11_1 = self._tensor_constant11
    expand_12 = torch.ops.aten.expand.default(_tensor_constant11_1, [1, 2, 5, 5]);  _tensor_constant11_1 = None
    gather_5 = torch.ops.aten.gather.default(add_27, -1, expand_12);  add_27 = expand_12 = None
    unsqueeze_36 = torch.ops.aten.unsqueeze.default(sum_19, 2)
    expand_13 = torch.ops.aten.expand.default(unsqueeze_36, [1, 2, 5, 5]);  unsqueeze_36 = None
    _tensor_constant11_2 = self._tensor_constant11
    expand_14 = torch.ops.aten.expand.default(_tensor_constant11_2, [1, 2, 5, 5]);  _tensor_constant11_2 = None
    gather_6 = torch.ops.aten.gather.default(expand_13, -1, expand_14);  expand_13 = expand_14 = None
    unsqueeze_37 = torch.ops.aten.unsqueeze.default(sum_18, 3)
    eq_13 = torch.ops.aten.eq.Scalar(unsqueeze_37, 4);  unsqueeze_37 = None
    mul_36 = torch.ops.aten.mul.Tensor(eq_13, 2.0);  eq_13 = None
    eq_14 = torch.ops.aten.eq.Scalar(gather_6, 4);  gather_6 = None
    mul_37 = torch.ops.aten.mul.Tensor(eq_14, 7.0);  eq_14 = None
    add_32 = torch.ops.aten.add.Tensor(mul_36, mul_37);  mul_36 = mul_37 = None
    unsqueeze_38 = torch.ops.aten.unsqueeze.default(sum_20, 2)
    eq_15 = torch.ops.aten.eq.Scalar(unsqueeze_38, 4);  unsqueeze_38 = None
    mul_38 = torch.ops.aten.mul.Tensor(eq_15, 10.0);  eq_15 = None
    add_33 = torch.ops.aten.add.Tensor(add_32, mul_38);  add_32 = mul_38 = None
    ge_1 = torch.ops.aten.ge.Tensor(unsqueeze_33, sub_6);  unsqueeze_33 = None
    mul_39 = torch.ops.aten.mul.Tensor(mul_35, ge_1);  ge_1 = None
    ge_2 = torch.ops.aten.ge.Tensor(unsqueeze_35, sub_6);  unsqueeze_35 = None
    mul_40 = torch.ops.aten.mul.Tensor(mul_35, ge_2);  ge_2 = None
    eq_16 = torch.ops.aten.eq.Scalar(sum_18, 5)
    any_4 = torch.ops.aten.any.dims(eq_16, [1, 2]);  eq_16 = None
    unsqueeze_39 = torch.ops.aten.unsqueeze.default(any_4, 1);  any_4 = None
    expand_15 = torch.ops.aten.expand.default(unsqueeze_39, [1, 2]);  unsqueeze_39 = None
    div_8 = torch.ops.aten.div.Tensor(clamp_min, 50)
    div_9 = torch.ops.aten.div.Tensor(add_30, 20)
    add_34 = torch.ops.aten.add.Tensor(clamp_min, add_30);  add_30 = None
    div_10 = torch.ops.aten.div.Tensor(add_34, 50);  add_34 = None
    _to_copy_12 = torch.ops.aten._to_copy.default(expand_15, dtype = torch.float32);  expand_15 = None
    eq_17 = torch.ops.aten.eq.Scalar(sum_18, 4);  sum_18 = None
    sum_26 = torch.ops.aten.sum.dim_IntList(eq_17, [-1]);  eq_17 = None
    div_11 = torch.ops.aten.div.Tensor(sum_26, 5);  sum_26 = None
    eq_18 = torch.ops.aten.eq.Scalar(sum_19, 4);  sum_19 = None
    sum_27 = torch.ops.aten.sum.dim_IntList(eq_18, [-1]);  eq_18 = None
    div_12 = torch.ops.aten.div.Tensor(sum_27, 5);  sum_27 = None
    eq_19 = torch.ops.aten.eq.Scalar(sum_20, 4);  sum_20 = None
    sum_28 = torch.ops.aten.sum.dim_IntList(eq_19, [-1]);  eq_19 = None
    div_13 = torch.ops.aten.div.Tensor(sum_28, 5);  sum_28 = None
    select_18 = torch.ops.aten.select.int(view_42, 2, 61)
    mul_41 = torch.ops.aten.mul.Tensor(select_18, 200);  select_18 = None
    sub_7 = torch.ops.aten.sub.Tensor(clamp_min, mul_41);  clamp_min = mul_41 = None
    div_14 = torch.ops.aten.div.Tensor(sub_7, 14);  sub_7 = None
    select_19 = torch.ops.aten.select.int(view_42, 2, 60)
    select_20 = torch.ops.aten.select.int(view_42, 2, 61);  view_42 = None
    select_21 = torch.ops.aten.select.int(x_1, 1, 170)
    unsqueeze_40 = torch.ops.aten.unsqueeze.default(select_21, 1);  select_21 = None
    expand_16 = torch.ops.aten.expand.default(unsqueeze_40, [1, 2]);  unsqueeze_40 = None
    slice_44 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    sum_29 = torch.ops.aten.sum.dim_IntList(slice_44, [-1], True);  slice_44 = None
    expand_17 = torch.ops.aten.expand.default(sum_29, [1, 2]);  sum_29 = None
    stack_2 = torch.ops.aten.stack.default([div_8, div_9, div_10, _to_copy_12, div_11, div_12, div_13, div_14, select_19, select_20, expand_16, expand_17], -1);  div_8 = div_9 = div_10 = _to_copy_12 = div_11 = div_12 = div_13 = div_14 = select_19 = select_20 = expand_16 = expand_17 = None
    expand_18 = torch.ops.aten.expand.default(sub_6, [1, 2, 5, 5])
    div_15 = torch.ops.aten.div.Tensor(expand_18, 5);  expand_18 = None
    mul_42 = torch.ops.aten.mul.Tensor(mul_35, gather_5)
    div_16 = torch.ops.aten.div.Tensor(mul_42, 5);  mul_42 = None
    mul_43 = torch.ops.aten.mul.Tensor(mul_35, add_33)
    div_17 = torch.ops.aten.div.Tensor(mul_43, 10);  mul_43 = None
    mul_44 = torch.ops.aten.mul.Tensor(mul_39, gather_5);  gather_5 = None
    div_18 = torch.ops.aten.div.Tensor(mul_44, 5);  mul_44 = None
    mul_45 = torch.ops.aten.mul.Tensor(mul_39, add_33);  add_33 = None
    div_19 = torch.ops.aten.div.Tensor(mul_45, 10);  mul_45 = None
    stack_3 = torch.ops.aten.stack.default([mul_35, div_15, mul_39, mul_40, div_16, div_17, div_18, div_19, view_43, gather_4], -1);  mul_35 = div_15 = mul_39 = mul_40 = div_16 = div_17 = div_18 = div_19 = view_43 = gather_4 = None
    view_45 = torch.ops.aten.view.default(stack_3, [1, 2, 250])
    cat_14 = torch.ops.aten.cat.default([stack_2, view_45], 2);  view_45 = None
    view_46 = torch.ops.aten.view.default(cat_14, [2, 262]);  cat_14 = None
    _param_constant79 = self._param_constant79
    t_30 = torch.ops.aten.t.default(_param_constant79);  _param_constant79 = None
    _param_constant80 = self._param_constant80
    addmm_29 = torch.ops.aten.addmm.default(_param_constant80, view_46, t_30);  _param_constant80 = view_46 = t_30 = None
    view_47 = torch.ops.aten.view.default(addmm_29, [1, 2, 128]);  addmm_29 = None
    silu_12 = torch.ops.aten.silu.default(view_47);  view_47 = None
    view_48 = torch.ops.aten.view.default(silu_12, [2, 128]);  silu_12 = None
    _param_constant81 = self._param_constant81
    t_31 = torch.ops.aten.t.default(_param_constant81);  _param_constant81 = None
    _param_constant82 = self._param_constant82
    addmm_30 = torch.ops.aten.addmm.default(_param_constant82, view_48, t_31);  _param_constant82 = view_48 = t_31 = None
    view_49 = torch.ops.aten.view.default(addmm_30, [1, 2, 64]);  addmm_30 = None
    silu_13 = torch.ops.aten.silu.default(view_49);  view_49 = None
    cat_15 = torch.ops.aten.cat.default([silu_13, stack_2], 2);  silu_13 = None
    view_50 = torch.ops.aten.view.default(cat_15, [1, 152]);  cat_15 = None
    _param_constant83 = self._param_constant83
    t_32 = torch.ops.aten.t.default(_param_constant83);  _param_constant83 = None
    _param_constant84 = self._param_constant84
    addmm_31 = torch.ops.aten.addmm.default(_param_constant84, view_50, t_32);  _param_constant84 = view_50 = t_32 = None
    silu_14 = torch.ops.aten.silu.default(addmm_31);  addmm_31 = None
    _param_constant85 = self._param_constant85
    t_33 = torch.ops.aten.t.default(_param_constant85);  _param_constant85 = None
    _param_constant86 = self._param_constant86
    addmm_32 = torch.ops.aten.addmm.default(_param_constant86, silu_14, t_33);  _param_constant86 = silu_14 = t_33 = None
    select_22 = torch.ops.aten.select.int(stack_3, 1, 0)
    select_23 = torch.ops.aten.select.int(stack_3, 1, 1)
    cat_16 = torch.ops.aten.cat.default([select_22, select_23], -1);  select_22 = select_23 = None
    view_51 = torch.ops.aten.view.default(cat_16, [25, 20]);  cat_16 = None
    _param_constant87 = self._param_constant87
    t_34 = torch.ops.aten.t.default(_param_constant87);  _param_constant87 = None
    _param_constant88 = self._param_constant88
    addmm_33 = torch.ops.aten.addmm.default(_param_constant88, view_51, t_34);  _param_constant88 = view_51 = t_34 = None
    view_52 = torch.ops.aten.view.default(addmm_33, [1, 5, 5, 32]);  addmm_33 = None
    silu_15 = torch.ops.aten.silu.default(view_52);  view_52 = None
    view_53 = torch.ops.aten.view.default(silu_15, [25, 32]);  silu_15 = None
    _param_constant89 = self._param_constant89
    t_35 = torch.ops.aten.t.default(_param_constant89);  _param_constant89 = None
    _param_constant90 = self._param_constant90
    addmm_34 = torch.ops.aten.addmm.default(_param_constant90, view_53, t_35);  _param_constant90 = view_53 = t_35 = None
    view_54 = torch.ops.aten.view.default(addmm_34, [1, 5, 5, 2]);  addmm_34 = None
    transpose_2 = torch.ops.aten.transpose.int(view_54, 1, 2);  view_54 = None
    unsqueeze_41 = torch.ops.aten.unsqueeze.default(mul_34, 3)
    select_24 = torch.ops.aten.select.int(sub_6, 1, 0)
    transpose_3 = torch.ops.aten.transpose.int(select_24, 1, 2);  select_24 = None
    unsqueeze_42 = torch.ops.aten.unsqueeze.default(transpose_3, 1);  transpose_3 = None
    ge_3 = torch.ops.aten.ge.Tensor(unsqueeze_41, unsqueeze_42);  unsqueeze_41 = unsqueeze_42 = None
    unsqueeze_43 = torch.ops.aten.unsqueeze.default(transpose_2, 1)
    select_25 = torch.ops.aten.select.int(unsqueeze_43, 4, 0);  unsqueeze_43 = None
    unsqueeze_44 = torch.ops.aten.unsqueeze.default(transpose_2, 1);  transpose_2 = None
    select_26 = torch.ops.aten.select.int(unsqueeze_44, 4, 1);  unsqueeze_44 = None
    mul_46 = torch.ops.aten.mul.Tensor(select_26, ge_3);  select_26 = ge_3 = None
    add_35 = torch.ops.aten.add.Tensor(select_25, mul_46);  select_25 = mul_46 = None
    constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(add_35, [0, 1], 0.0);  add_35 = None
    view_55 = torch.ops.aten.view.default(constant_pad_nd_3, [1, 180]);  constant_pad_nd_3 = None
    add_36 = torch.ops.aten.add.Tensor(index_select, view_55);  index_select = view_55 = None
    add_37 = torch.ops.aten.add.Tensor(stack_1, addmm_32);  stack_1 = addmm_32 = None
    round_8 = torch.ops.aten.round.default(mul_34)
    select_27 = torch.ops.aten.select.int(x_1, 1, 164)
    unsqueeze_45 = torch.ops.aten.unsqueeze.default(select_27, 1);  select_27 = None
    unsqueeze_46 = torch.ops.aten.unsqueeze.default(unsqueeze_45, 2);  unsqueeze_45 = None
    _tensor_constant13 = self._tensor_constant13
    mul_47 = torch.ops.aten.mul.Tensor(unsqueeze_46, _tensor_constant13);  _tensor_constant13 = None
    select_28 = torch.ops.aten.select.int(stack_2, 2, 8)
    mul_48 = torch.ops.aten.mul.Tensor(select_28, 7);  select_28 = None
    round_9 = torch.ops.aten.round.default(mul_48);  mul_48 = None
    select_29 = torch.ops.aten.select.int(round_9, 1, 0)
    select_30 = torch.ops.aten.select.int(sub_6, 1, 0)
    select_31 = torch.ops.aten.select.int(stack_3, 1, 0)
    unsqueeze_47 = torch.ops.aten.unsqueeze.default(round_8, -1)
    select_32 = torch.ops.aten.select.int(select_31, 3, 0)
    transpose_4 = torch.ops.aten.transpose.int(select_32, 1, 2);  select_32 = None
    unsqueeze_48 = torch.ops.aten.unsqueeze.default(transpose_4, 1);  transpose_4 = None
    _to_copy_13 = torch.ops.aten._to_copy.default(unsqueeze_48, dtype = torch.bool);  unsqueeze_48 = None
    gt_9 = torch.ops.aten.gt.Scalar(unsqueeze_47, 0)
    bitwise_and_6 = torch.ops.aten.bitwise_and.Tensor(_to_copy_13, gt_9);  _to_copy_13 = gt_9 = None
    unsqueeze_49 = torch.ops.aten.unsqueeze.default(select_30, 1);  select_30 = None
    select_33 = torch.ops.aten.select.int(unsqueeze_49, 3, 0);  unsqueeze_49 = None
    unsqueeze_50 = torch.ops.aten.unsqueeze.default(select_33, 2);  select_33 = None
    sub_8 = torch.ops.aten.sub.Tensor(unsqueeze_47, unsqueeze_50);  unsqueeze_50 = None
    ge_4 = torch.ops.aten.ge.Scalar(sub_8, 0)
    bitwise_and_7 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_6, ge_4);  ge_4 = None
    select_34 = torch.ops.aten.select.int(select_31, 3, 4)
    transpose_5 = torch.ops.aten.transpose.int(select_34, 1, 2);  select_34 = None
    unsqueeze_51 = torch.ops.aten.unsqueeze.default(transpose_5, 1);  transpose_5 = None
    mul_49 = torch.ops.aten.mul.Tensor(unsqueeze_51, 5);  unsqueeze_51 = None
    select_35 = torch.ops.aten.select.int(select_31, 3, 5);  select_31 = None
    transpose_6 = torch.ops.aten.transpose.int(select_35, 1, 2);  select_35 = None
    unsqueeze_52 = torch.ops.aten.unsqueeze.default(transpose_6, 1);  transpose_6 = None
    mul_50 = torch.ops.aten.mul.Tensor(unsqueeze_52, 10);  unsqueeze_52 = None
    unsqueeze_53 = torch.ops.aten.unsqueeze.default(select_29, 1);  select_29 = None
    unsqueeze_54 = torch.ops.aten.unsqueeze.default(unsqueeze_53, 2);  unsqueeze_53 = None
    unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, 3);  unsqueeze_54 = None
    clamp_min_1 = torch.ops.aten.clamp_min.default(sub_8, 0);  sub_8 = None
    cat_17 = torch.ops.aten.cat.default([clamp_min_1, unsqueeze_47], -1);  clamp_min_1 = unsqueeze_47 = None
    add_38 = torch.ops.aten.add.Tensor(unsqueeze_55, cat_17);  cat_17 = None
    unsqueeze_56 = torch.ops.aten.unsqueeze.default(mul_47, -1)
    add_39 = torch.ops.aten.add.Tensor(add_38, unsqueeze_56);  add_38 = unsqueeze_56 = None
    clamp_1 = torch.ops.aten.clamp.default(add_39, 0, 7);  add_39 = None
    _to_copy_14 = torch.ops.aten._to_copy.default(clamp_1, dtype = torch.int64);  clamp_1 = None
    _tensor_constant14 = self._tensor_constant14
    index_5 = torch.ops.aten.index.Tensor(_tensor_constant14, [_to_copy_14]);  _tensor_constant14 = _to_copy_14 = None
    _to_copy_15 = torch.ops.aten._to_copy.default(unsqueeze_55, dtype = torch.int64);  unsqueeze_55 = None
    _tensor_constant14_1 = self._tensor_constant14
    index_6 = torch.ops.aten.index.Tensor(_tensor_constant14_1, [_to_copy_15]);  _tensor_constant14_1 = _to_copy_15 = None
    sub_9 = torch.ops.aten.sub.Tensor(index_5, index_6);  index_5 = index_6 = None
    mul_51 = torch.ops.aten.mul.Tensor(bitwise_and_7, mul_49);  mul_49 = None
    slice_45 = torch.ops.aten.slice.Tensor(sub_9, 3, 0, 5)
    sub_10 = torch.ops.aten.sub.Tensor(mul_51, slice_45);  mul_51 = slice_45 = None
    mul_52 = torch.ops.aten.mul.Tensor(bitwise_and_7, mul_50);  mul_50 = None
    bitwise_not_5 = torch.ops.aten.bitwise_not.default(bitwise_and_6)
    masked_fill_1 = torch.ops.aten.masked_fill.Scalar(sub_10, bitwise_not_5, -99.0);  bitwise_not_5 = None
    slice_46 = torch.ops.aten.slice.Tensor(sub_9, 3, 5, 9223372036854775807)
    neg_2 = torch.ops.aten.neg.default(slice_46);  slice_46 = None
    cat_18 = torch.ops.aten.cat.default([masked_fill_1, neg_2], -1);  masked_fill_1 = neg_2 = None
    amax_1 = torch.ops.aten.amax.default(cat_18, [-1]);  cat_18 = None
    add_40 = torch.ops.aten.add.Tensor(sub_10, mul_52)
    bitwise_not_6 = torch.ops.aten.bitwise_not.default(bitwise_and_6)
    masked_fill_2 = torch.ops.aten.masked_fill.Scalar(add_40, bitwise_not_6, -99.0);  add_40 = bitwise_not_6 = None
    slice_47 = torch.ops.aten.slice.Tensor(sub_9, 3, 5, 9223372036854775807)
    neg_3 = torch.ops.aten.neg.default(slice_47);  slice_47 = None
    cat_19 = torch.ops.aten.cat.default([masked_fill_2, neg_3], -1);  masked_fill_2 = neg_3 = None
    amax_2 = torch.ops.aten.amax.default(cat_19, [-1]);  cat_19 = None
    gt_10 = torch.ops.aten.gt.Scalar(round_8, 0)
    mul_53 = torch.ops.aten.mul.Tensor(amax_1, gt_10);  amax_1 = None
    mul_54 = torch.ops.aten.mul.Tensor(amax_2, gt_10);  amax_2 = gt_10 = None
    mul_55 = torch.ops.aten.mul.Tensor(sub_10, bitwise_and_6);  sub_10 = bitwise_and_6 = None
    select_36 = torch.ops.aten.select.int(round_9, 1, 1)
    select_37 = torch.ops.aten.select.int(sub_6, 1, 1)
    select_38 = torch.ops.aten.select.int(stack_3, 1, 1)
    unsqueeze_57 = torch.ops.aten.unsqueeze.default(round_8, -1)
    select_39 = torch.ops.aten.select.int(select_38, 3, 0)
    transpose_7 = torch.ops.aten.transpose.int(select_39, 1, 2);  select_39 = None
    unsqueeze_58 = torch.ops.aten.unsqueeze.default(transpose_7, 1);  transpose_7 = None
    _to_copy_16 = torch.ops.aten._to_copy.default(unsqueeze_58, dtype = torch.bool);  unsqueeze_58 = None
    gt_11 = torch.ops.aten.gt.Scalar(unsqueeze_57, 0)
    bitwise_and_8 = torch.ops.aten.bitwise_and.Tensor(_to_copy_16, gt_11);  _to_copy_16 = gt_11 = None
    unsqueeze_59 = torch.ops.aten.unsqueeze.default(select_37, 1);  select_37 = None
    select_40 = torch.ops.aten.select.int(unsqueeze_59, 3, 0);  unsqueeze_59 = None
    unsqueeze_60 = torch.ops.aten.unsqueeze.default(select_40, 2);  select_40 = None
    sub_11 = torch.ops.aten.sub.Tensor(unsqueeze_57, unsqueeze_60);  unsqueeze_60 = None
    ge_5 = torch.ops.aten.ge.Scalar(sub_11, 0)
    bitwise_and_9 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_8, ge_5);  ge_5 = None
    select_41 = torch.ops.aten.select.int(select_38, 3, 4)
    transpose_8 = torch.ops.aten.transpose.int(select_41, 1, 2);  select_41 = None
    unsqueeze_61 = torch.ops.aten.unsqueeze.default(transpose_8, 1);  transpose_8 = None
    mul_56 = torch.ops.aten.mul.Tensor(unsqueeze_61, 5);  unsqueeze_61 = None
    select_42 = torch.ops.aten.select.int(select_38, 3, 5);  select_38 = None
    transpose_9 = torch.ops.aten.transpose.int(select_42, 1, 2);  select_42 = None
    unsqueeze_62 = torch.ops.aten.unsqueeze.default(transpose_9, 1);  transpose_9 = None
    mul_57 = torch.ops.aten.mul.Tensor(unsqueeze_62, 10);  unsqueeze_62 = None
    unsqueeze_63 = torch.ops.aten.unsqueeze.default(select_36, 1);  select_36 = None
    unsqueeze_64 = torch.ops.aten.unsqueeze.default(unsqueeze_63, 2);  unsqueeze_63 = None
    unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, 3);  unsqueeze_64 = None
    clamp_min_2 = torch.ops.aten.clamp_min.default(sub_11, 0);  sub_11 = None
    cat_20 = torch.ops.aten.cat.default([clamp_min_2, unsqueeze_57], -1);  clamp_min_2 = unsqueeze_57 = None
    add_41 = torch.ops.aten.add.Tensor(unsqueeze_65, cat_20);  cat_20 = None
    unsqueeze_66 = torch.ops.aten.unsqueeze.default(mul_47, -1)
    add_42 = torch.ops.aten.add.Tensor(add_41, unsqueeze_66);  add_41 = unsqueeze_66 = None
    clamp_2 = torch.ops.aten.clamp.default(add_42, 0, 7);  add_42 = None
    _to_copy_17 = torch.ops.aten._to_copy.default(clamp_2, dtype = torch.int64);  clamp_2 = None
    _tensor_constant14_2 = self._tensor_constant14
    index_7 = torch.ops.aten.index.Tensor(_tensor_constant14_2, [_to_copy_17]);  _tensor_constant14_2 = _to_copy_17 = None
    _to_copy_18 = torch.ops.aten._to_copy.default(unsqueeze_65, dtype = torch.int64);  unsqueeze_65 = None
    _tensor_constant14_3 = self._tensor_constant14
    index_8 = torch.ops.aten.index.Tensor(_tensor_constant14_3, [_to_copy_18]);  _tensor_constant14_3 = _to_copy_18 = None
    sub_12 = torch.ops.aten.sub.Tensor(index_7, index_8);  index_7 = index_8 = None
    mul_58 = torch.ops.aten.mul.Tensor(bitwise_and_9, mul_56);  mul_56 = None
    slice_48 = torch.ops.aten.slice.Tensor(sub_12, 3, 0, 5)
    sub_13 = torch.ops.aten.sub.Tensor(mul_58, slice_48);  mul_58 = slice_48 = None
    mul_59 = torch.ops.aten.mul.Tensor(bitwise_and_9, mul_57);  mul_57 = None
    bitwise_not_7 = torch.ops.aten.bitwise_not.default(bitwise_and_8)
    masked_fill_3 = torch.ops.aten.masked_fill.Scalar(sub_13, bitwise_not_7, -99.0);  bitwise_not_7 = None
    slice_49 = torch.ops.aten.slice.Tensor(sub_12, 3, 5, 9223372036854775807)
    neg_4 = torch.ops.aten.neg.default(slice_49);  slice_49 = None
    cat_21 = torch.ops.aten.cat.default([masked_fill_3, neg_4], -1);  masked_fill_3 = neg_4 = None
    amax_3 = torch.ops.aten.amax.default(cat_21, [-1]);  cat_21 = None
    add_43 = torch.ops.aten.add.Tensor(sub_13, mul_59);  mul_59 = None
    bitwise_not_8 = torch.ops.aten.bitwise_not.default(bitwise_and_8)
    masked_fill_4 = torch.ops.aten.masked_fill.Scalar(add_43, bitwise_not_8, -99.0);  add_43 = bitwise_not_8 = None
    slice_50 = torch.ops.aten.slice.Tensor(sub_12, 3, 5, 9223372036854775807);  sub_12 = None
    neg_5 = torch.ops.aten.neg.default(slice_50);  slice_50 = None
    cat_22 = torch.ops.aten.cat.default([masked_fill_4, neg_5], -1);  masked_fill_4 = neg_5 = None
    amax_4 = torch.ops.aten.amax.default(cat_22, [-1]);  cat_22 = None
    gt_12 = torch.ops.aten.gt.Scalar(round_8, 0)
    mul_60 = torch.ops.aten.mul.Tensor(amax_3, gt_12);  amax_3 = None
    mul_61 = torch.ops.aten.mul.Tensor(amax_4, gt_12);  amax_4 = gt_12 = None
    mul_62 = torch.ops.aten.mul.Tensor(sub_13, bitwise_and_8);  sub_13 = bitwise_and_8 = mul_62 = None
    slice_51 = torch.ops.aten.slice.Tensor(round_8, 1, 5, 6)
    _tensor_constant13_1 = self._tensor_constant13
    bitwise_not_9 = torch.ops.aten.bitwise_not.default(_tensor_constant13_1);  _tensor_constant13_1 = None
    mul_63 = torch.ops.aten.mul.Tensor(round_8, bitwise_not_9);  bitwise_not_9 = None
    add_44 = torch.ops.aten.add.Tensor(slice_51, mul_63);  slice_51 = mul_63 = None
    _tensor_constant13_2 = self._tensor_constant13
    bitwise_not_10 = torch.ops.aten.bitwise_not.default(_tensor_constant13_2);  _tensor_constant13_2 = None
    mul_64 = torch.ops.aten.mul.Tensor(unsqueeze_46, bitwise_not_10);  unsqueeze_46 = bitwise_not_10 = None
    select_43 = torch.ops.aten.select.int(round_9, 1, 1)
    select_44 = torch.ops.aten.select.int(sub_6, 1, 1)
    select_45 = torch.ops.aten.select.int(stack_3, 1, 1)
    unsqueeze_67 = torch.ops.aten.unsqueeze.default(add_44, -1)
    select_46 = torch.ops.aten.select.int(select_45, 3, 0)
    transpose_10 = torch.ops.aten.transpose.int(select_46, 1, 2);  select_46 = None
    unsqueeze_68 = torch.ops.aten.unsqueeze.default(transpose_10, 1);  transpose_10 = None
    _to_copy_19 = torch.ops.aten._to_copy.default(unsqueeze_68, dtype = torch.bool);  unsqueeze_68 = None
    gt_13 = torch.ops.aten.gt.Scalar(unsqueeze_67, 0)
    bitwise_and_10 = torch.ops.aten.bitwise_and.Tensor(_to_copy_19, gt_13);  _to_copy_19 = gt_13 = None
    unsqueeze_69 = torch.ops.aten.unsqueeze.default(select_44, 1);  select_44 = None
    select_47 = torch.ops.aten.select.int(unsqueeze_69, 3, 0);  unsqueeze_69 = None
    unsqueeze_70 = torch.ops.aten.unsqueeze.default(select_47, 2);  select_47 = None
    sub_14 = torch.ops.aten.sub.Tensor(unsqueeze_67, unsqueeze_70);  unsqueeze_70 = None
    ge_6 = torch.ops.aten.ge.Scalar(sub_14, 0)
    bitwise_and_11 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_10, ge_6);  ge_6 = None
    select_48 = torch.ops.aten.select.int(select_45, 3, 4)
    transpose_11 = torch.ops.aten.transpose.int(select_48, 1, 2);  select_48 = None
    unsqueeze_71 = torch.ops.aten.unsqueeze.default(transpose_11, 1);  transpose_11 = None
    mul_65 = torch.ops.aten.mul.Tensor(unsqueeze_71, 5);  unsqueeze_71 = None
    select_49 = torch.ops.aten.select.int(select_45, 3, 5);  select_45 = None
    transpose_12 = torch.ops.aten.transpose.int(select_49, 1, 2);  select_49 = None
    unsqueeze_72 = torch.ops.aten.unsqueeze.default(transpose_12, 1);  transpose_12 = None
    mul_66 = torch.ops.aten.mul.Tensor(unsqueeze_72, 10);  unsqueeze_72 = None
    unsqueeze_73 = torch.ops.aten.unsqueeze.default(select_43, 1);  select_43 = None
    unsqueeze_74 = torch.ops.aten.unsqueeze.default(unsqueeze_73, 2);  unsqueeze_73 = None
    unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, 3);  unsqueeze_74 = None
    clamp_min_3 = torch.ops.aten.clamp_min.default(sub_14, 0);  sub_14 = None
    cat_23 = torch.ops.aten.cat.default([clamp_min_3, unsqueeze_67], -1);  clamp_min_3 = unsqueeze_67 = None
    add_45 = torch.ops.aten.add.Tensor(unsqueeze_75, cat_23);  cat_23 = None
    unsqueeze_76 = torch.ops.aten.unsqueeze.default(mul_64, -1);  mul_64 = None
    add_46 = torch.ops.aten.add.Tensor(add_45, unsqueeze_76);  add_45 = unsqueeze_76 = None
    clamp_3 = torch.ops.aten.clamp.default(add_46, 0, 7);  add_46 = None
    _to_copy_20 = torch.ops.aten._to_copy.default(clamp_3, dtype = torch.int64);  clamp_3 = None
    _tensor_constant14_4 = self._tensor_constant14
    index_9 = torch.ops.aten.index.Tensor(_tensor_constant14_4, [_to_copy_20]);  _tensor_constant14_4 = _to_copy_20 = None
    _to_copy_21 = torch.ops.aten._to_copy.default(unsqueeze_75, dtype = torch.int64);  unsqueeze_75 = None
    _tensor_constant14_5 = self._tensor_constant14
    index_10 = torch.ops.aten.index.Tensor(_tensor_constant14_5, [_to_copy_21]);  _tensor_constant14_5 = _to_copy_21 = None
    sub_15 = torch.ops.aten.sub.Tensor(index_9, index_10);  index_9 = index_10 = None
    mul_67 = torch.ops.aten.mul.Tensor(bitwise_and_11, mul_65);  mul_65 = None
    slice_52 = torch.ops.aten.slice.Tensor(sub_15, 3, 0, 5)
    sub_16 = torch.ops.aten.sub.Tensor(mul_67, slice_52);  mul_67 = slice_52 = None
    mul_68 = torch.ops.aten.mul.Tensor(bitwise_and_11, mul_66);  bitwise_and_11 = mul_66 = None
    bitwise_not_11 = torch.ops.aten.bitwise_not.default(bitwise_and_10)
    masked_fill_5 = torch.ops.aten.masked_fill.Scalar(sub_16, bitwise_not_11, -99.0);  bitwise_not_11 = None
    slice_53 = torch.ops.aten.slice.Tensor(sub_15, 3, 5, 9223372036854775807)
    neg_6 = torch.ops.aten.neg.default(slice_53);  slice_53 = None
    cat_24 = torch.ops.aten.cat.default([masked_fill_5, neg_6], -1);  masked_fill_5 = neg_6 = None
    amax_5 = torch.ops.aten.amax.default(cat_24, [-1]);  cat_24 = None
    add_47 = torch.ops.aten.add.Tensor(sub_16, mul_68);  mul_68 = None
    bitwise_not_12 = torch.ops.aten.bitwise_not.default(bitwise_and_10)
    masked_fill_6 = torch.ops.aten.masked_fill.Scalar(add_47, bitwise_not_12, -99.0);  add_47 = bitwise_not_12 = None
    slice_54 = torch.ops.aten.slice.Tensor(sub_15, 3, 5, 9223372036854775807);  sub_15 = None
    neg_7 = torch.ops.aten.neg.default(slice_54);  slice_54 = None
    cat_25 = torch.ops.aten.cat.default([masked_fill_6, neg_7], -1);  masked_fill_6 = neg_7 = None
    amax_6 = torch.ops.aten.amax.default(cat_25, [-1]);  cat_25 = None
    gt_14 = torch.ops.aten.gt.Scalar(add_44, 0)
    mul_69 = torch.ops.aten.mul.Tensor(amax_5, gt_14);  amax_5 = None
    mul_70 = torch.ops.aten.mul.Tensor(amax_6, gt_14);  amax_6 = gt_14 = None
    mul_71 = torch.ops.aten.mul.Tensor(sub_16, bitwise_and_10);  sub_16 = bitwise_and_10 = mul_71 = None
    zeros_like = torch.ops.aten.zeros_like.default(round_8, pin_memory = False)
    slice_55 = torch.ops.aten.slice.Tensor(round_8, 1, 5, 6)
    _tensor_constant13_3 = self._tensor_constant13
    where_1 = torch.ops.aten.where.self(_tensor_constant13_3, zeros_like, slice_55);  _tensor_constant13_3 = zeros_like = slice_55 = None
    unsqueeze_77 = torch.ops.aten.unsqueeze.default(where_1, 3);  where_1 = None
    unsqueeze_78 = torch.ops.aten.unsqueeze.default(add_44, 2);  add_44 = None
    _tensor_constant15 = self._tensor_constant15
    where_2 = torch.ops.aten.where.self(_tensor_constant15, unsqueeze_77, unsqueeze_78);  _tensor_constant15 = unsqueeze_77 = unsqueeze_78 = None
    zeros_like_1 = torch.ops.aten.zeros_like.default(mul_60, pin_memory = False)
    slice_56 = torch.ops.aten.slice.Tensor(mul_60, 1, 5, 6)
    _tensor_constant13_4 = self._tensor_constant13
    where_3 = torch.ops.aten.where.self(_tensor_constant13_4, zeros_like_1, slice_56);  _tensor_constant13_4 = zeros_like_1 = slice_56 = None
    unsqueeze_79 = torch.ops.aten.unsqueeze.default(where_3, 3);  where_3 = None
    unsqueeze_80 = torch.ops.aten.unsqueeze.default(mul_69, 2);  mul_69 = None
    _tensor_constant15_1 = self._tensor_constant15
    where_4 = torch.ops.aten.where.self(_tensor_constant15_1, unsqueeze_79, unsqueeze_80);  _tensor_constant15_1 = unsqueeze_79 = unsqueeze_80 = None
    zeros_like_2 = torch.ops.aten.zeros_like.default(mul_61, pin_memory = False)
    slice_57 = torch.ops.aten.slice.Tensor(mul_61, 1, 5, 6)
    _tensor_constant13_5 = self._tensor_constant13
    where_5 = torch.ops.aten.where.self(_tensor_constant13_5, zeros_like_2, slice_57);  _tensor_constant13_5 = zeros_like_2 = slice_57 = None
    unsqueeze_81 = torch.ops.aten.unsqueeze.default(where_5, 3);  where_5 = None
    unsqueeze_82 = torch.ops.aten.unsqueeze.default(mul_70, 2);  mul_70 = None
    _tensor_constant15_2 = self._tensor_constant15
    where_6 = torch.ops.aten.where.self(_tensor_constant15_2, unsqueeze_81, unsqueeze_82);  _tensor_constant15_2 = unsqueeze_81 = unsqueeze_82 = None
    gt_15 = torch.ops.aten.gt.Scalar(where_2, 0)
    div_20 = torch.ops.aten.div.Tensor(round_8, 5)
    _tensor_constant13_6 = self._tensor_constant13
    expand_19 = torch.ops.aten.expand.default(_tensor_constant13_6, [1, 6, 5]);  _tensor_constant13_6 = None
    _to_copy_22 = torch.ops.aten._to_copy.default(expand_19, dtype = torch.float32);  expand_19 = None
    expand_20 = torch.ops.aten.expand.default(mul_47, [1, 6, 5]);  mul_47 = None
    slice_58 = torch.ops.aten.slice.Tensor(round_8, 1, 5, 6)
    expand_21 = torch.ops.aten.expand.default(slice_58, [1, 6, 5]);  slice_58 = None
    div_21 = torch.ops.aten.div.Tensor(expand_21, 5);  expand_21 = None
    sum_30 = torch.ops.aten.sum.dim_IntList(round_8, [1], True)
    expand_22 = torch.ops.aten.expand.default(sum_30, [1, 6, 5]);  sum_30 = None
    div_22 = torch.ops.aten.div.Tensor(expand_22, 10);  expand_22 = None
    amax_7 = torch.ops.aten.amax.default(round_8, [1], True);  round_8 = None
    expand_23 = torch.ops.aten.expand.default(amax_7, [1, 6, 5]);  amax_7 = None
    div_23 = torch.ops.aten.div.Tensor(expand_23, 5);  expand_23 = None
    div_24 = torch.ops.aten.div.Tensor(mul_53, 7);  mul_53 = None
    div_25 = torch.ops.aten.div.Tensor(mul_54, 12);  mul_54 = None
    div_26 = torch.ops.aten.div.Tensor(mul_60, 7);  mul_60 = None
    div_27 = torch.ops.aten.div.Tensor(mul_61, 12);  mul_61 = None
    any_5 = torch.ops.aten.any.dim(gt_15, -1)
    bitwise_not_13 = torch.ops.aten.bitwise_not.default(gt_15)
    masked_fill_7 = torch.ops.aten.masked_fill.Scalar(where_4, bitwise_not_13, -99.0);  bitwise_not_13 = None
    amax_8 = torch.ops.aten.amax.default(masked_fill_7, [-1]);  masked_fill_7 = None
    scalar_tensor = torch.ops.aten.scalar_tensor.default(0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'))
    where_7 = torch.ops.aten.where.self(any_5, amax_8, scalar_tensor);  any_5 = amax_8 = scalar_tensor = None
    div_28 = torch.ops.aten.div.Tensor(where_7, 7);  where_7 = None
    any_6 = torch.ops.aten.any.dim(gt_15, -1)
    bitwise_not_14 = torch.ops.aten.bitwise_not.default(gt_15)
    masked_fill_8 = torch.ops.aten.masked_fill.Scalar(where_6, bitwise_not_14, -99.0);  bitwise_not_14 = None
    amax_9 = torch.ops.aten.amax.default(masked_fill_8, [-1]);  masked_fill_8 = None
    scalar_tensor_1 = torch.ops.aten.scalar_tensor.default(0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'))
    where_8 = torch.ops.aten.where.self(any_6, amax_9, scalar_tensor_1);  any_6 = amax_9 = scalar_tensor_1 = None
    div_29 = torch.ops.aten.div.Tensor(where_8, 12);  where_8 = None
    clamp_min_4 = torch.ops.aten.clamp_min.default(where_4, 0);  where_4 = None
    sum_31 = torch.ops.aten.sum.dim_IntList(clamp_min_4, [-1]);  clamp_min_4 = None
    div_30 = torch.ops.aten.div.Tensor(sum_31, 12);  sum_31 = None
    clamp_min_5 = torch.ops.aten.clamp_min.default(where_6, 0);  where_6 = None
    sum_32 = torch.ops.aten.sum.dim_IntList(clamp_min_5, [-1]);  clamp_min_5 = None
    div_31 = torch.ops.aten.div.Tensor(sum_32, 20);  sum_32 = None
    amax_10 = torch.ops.aten.amax.default(where_2, [-1])
    div_32 = torch.ops.aten.div.Tensor(amax_10, 5);  amax_10 = None
    sum_33 = torch.ops.aten.sum.dim_IntList(where_2, [-1]);  where_2 = None
    div_33 = torch.ops.aten.div.Tensor(sum_33, 20);  sum_33 = None
    _to_copy_23 = torch.ops.aten._to_copy.default(gt_15, dtype = torch.float32);  gt_15 = None
    sum_34 = torch.ops.aten.sum.dim_IntList(_to_copy_23, [-1]);  _to_copy_23 = None
    div_34 = torch.ops.aten.div.Tensor(sum_34, 5);  sum_34 = None
    select_50 = torch.ops.aten.select.int(stack_2, 1, 0)
    select_51 = torch.ops.aten.select.int(select_50, 1, 3);  select_50 = None
    unsqueeze_83 = torch.ops.aten.unsqueeze.default(select_51, 1);  select_51 = None
    unsqueeze_84 = torch.ops.aten.unsqueeze.default(unsqueeze_83, 2);  unsqueeze_83 = None
    expand_24 = torch.ops.aten.expand.default(unsqueeze_84, [1, 6, 5]);  unsqueeze_84 = None
    select_52 = torch.ops.aten.select.int(x_1, 1, 170)
    unsqueeze_85 = torch.ops.aten.unsqueeze.default(select_52, 1);  select_52 = None
    unsqueeze_86 = torch.ops.aten.unsqueeze.default(unsqueeze_85, 2);  unsqueeze_85 = None
    expand_25 = torch.ops.aten.expand.default(unsqueeze_86, [1, 6, 5]);  unsqueeze_86 = None
    select_53 = torch.ops.aten.select.int(round_9, 1, 0)
    unsqueeze_87 = torch.ops.aten.unsqueeze.default(select_53, 1);  select_53 = None
    unsqueeze_88 = torch.ops.aten.unsqueeze.default(unsqueeze_87, 2);  unsqueeze_87 = None
    expand_26 = torch.ops.aten.expand.default(unsqueeze_88, [1, 6, 5]);  unsqueeze_88 = None
    div_35 = torch.ops.aten.div.Tensor(expand_26, 7);  expand_26 = None
    select_54 = torch.ops.aten.select.int(round_9, 1, 1);  round_9 = None
    unsqueeze_89 = torch.ops.aten.unsqueeze.default(select_54, 1);  select_54 = None
    unsqueeze_90 = torch.ops.aten.unsqueeze.default(unsqueeze_89, 2);  unsqueeze_89 = None
    expand_27 = torch.ops.aten.expand.default(unsqueeze_90, [1, 6, 5]);  unsqueeze_90 = None
    div_36 = torch.ops.aten.div.Tensor(expand_27, 7);  expand_27 = None
    stack_4 = torch.ops.aten.stack.default([div_20, _to_copy_22, expand_20, div_21, div_22, div_23, div_24, div_25, div_26, div_27, div_28, div_29, div_30, div_31, div_32, div_33, div_34, expand_24, expand_25, div_35, div_36], -1);  div_20 = _to_copy_22 = expand_20 = div_21 = div_22 = div_23 = div_24 = div_25 = div_26 = div_27 = div_28 = div_29 = div_30 = div_31 = div_32 = div_33 = div_34 = expand_24 = expand_25 = div_35 = div_36 = None
    div_37 = torch.ops.aten.div.Tensor(mul_55, 7);  mul_55 = None
    div_38 = torch.ops.aten.div.Tensor(mul_52, 10);  mul_52 = None
    div_39 = torch.ops.aten.div.Tensor(sub_9, 14);  sub_9 = None
    _to_copy_24 = torch.ops.aten._to_copy.default(bitwise_and_7, dtype = torch.float32);  bitwise_and_7 = None
    _to_copy_25 = torch.ops.aten._to_copy.default(bitwise_and_9, dtype = torch.float32);  bitwise_and_9 = None
    cat_26 = torch.ops.aten.cat.default([stack_4, div_37, div_38, div_39, _to_copy_24, _to_copy_25], -1);  stack_4 = div_37 = div_38 = div_39 = _to_copy_24 = _to_copy_25 = None
    view_56 = torch.ops.aten.view.default(cat_26, [30, 47])
    _param_constant91 = self._param_constant91
    t_36 = torch.ops.aten.t.default(_param_constant91);  _param_constant91 = None
    _param_constant92 = self._param_constant92
    addmm_35 = torch.ops.aten.addmm.default(_param_constant92, view_56, t_36);  _param_constant92 = view_56 = t_36 = None
    view_57 = torch.ops.aten.view.default(addmm_35, [1, 6, 5, 48]);  addmm_35 = None
    silu_16 = torch.ops.aten.silu.default(view_57);  view_57 = None
    view_58 = torch.ops.aten.view.default(silu_16, [30, 48]);  silu_16 = None
    _param_constant93 = self._param_constant93
    t_37 = torch.ops.aten.t.default(_param_constant93);  _param_constant93 = None
    _param_constant94 = self._param_constant94
    addmm_36 = torch.ops.aten.addmm.default(_param_constant94, view_58, t_37);  _param_constant94 = view_58 = t_37 = None
    view_59 = torch.ops.aten.view.default(addmm_36, [1, 6, 5, 32]);  addmm_36 = None
    silu_17 = torch.ops.aten.silu.default(view_59);  view_59 = None
    gt_16 = torch.ops.aten.gt.Scalar(mul_34, 0)
    unsqueeze_91 = torch.ops.aten.unsqueeze.default(gt_16, -1);  gt_16 = None
    mul_72 = torch.ops.aten.mul.Tensor(silu_17, unsqueeze_91);  silu_17 = unsqueeze_91 = None
    view_60 = torch.ops.aten.view.default(mul_72, [30, 32])
    _param_constant95 = self._param_constant95
    t_38 = torch.ops.aten.t.default(_param_constant95);  _param_constant95 = None
    _param_constant96 = self._param_constant96
    addmm_37 = torch.ops.aten.addmm.default(_param_constant96, view_60, t_38);  _param_constant96 = view_60 = t_38 = None
    view_61 = torch.ops.aten.view.default(addmm_37, [1, 6, 5, 6]);  addmm_37 = None
    view_62 = torch.ops.aten.view.default(view_61, [1, 180]);  view_61 = None
    slice_59 = torch.ops.aten.slice.Tensor(mul_72, 1, 0, 5)
    sum_35 = torch.ops.aten.sum.dim_IntList(slice_59, [1, 2]);  slice_59 = None
    div_40 = torch.ops.aten.div.Tensor(sum_35, 10);  sum_35 = None
    select_55 = torch.ops.aten.select.int(mul_72, 1, 5)
    sum_36 = torch.ops.aten.sum.dim_IntList(select_55, [1]);  select_55 = None
    div_41 = torch.ops.aten.div.Tensor(sum_36, 5);  sum_36 = None
    amax_11 = torch.ops.aten.amax.default(mul_72, [1, 2]);  mul_72 = None
    cat_27 = torch.ops.aten.cat.default([div_40, div_41, amax_11], 1);  div_40 = div_41 = amax_11 = None
    _param_constant97 = self._param_constant97
    t_39 = torch.ops.aten.t.default(_param_constant97);  _param_constant97 = None
    _param_constant98 = self._param_constant98
    addmm_38 = torch.ops.aten.addmm.default(_param_constant98, cat_27, t_39);  _param_constant98 = cat_27 = t_39 = None
    silu_18 = torch.ops.aten.silu.default(addmm_38);  addmm_38 = None
    _param_constant99 = self._param_constant99
    t_40 = torch.ops.aten.t.default(_param_constant99);  _param_constant99 = None
    _param_constant100 = self._param_constant100
    addmm_39 = torch.ops.aten.addmm.default(_param_constant100, silu_18, t_40);  _param_constant100 = silu_18 = t_40 = None
    add_48 = torch.ops.aten.add.Tensor(add_36, view_62);  add_36 = view_62 = None
    add_49 = torch.ops.aten.add.Tensor(add_37, addmm_39);  add_37 = addmm_39 = None
    slice_60 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 154)
    view_63 = torch.ops.aten.view.default(slice_60, [-1, 2, 62]);  slice_60 = None
    slice_61 = torch.ops.aten.slice.Tensor(view_63, 2, 0, 25)
    view_64 = torch.ops.aten.view.default(slice_61, [1, 2, 5, 5]);  slice_61 = None
    gt_17 = torch.ops.aten.gt.Scalar(view_64, 0.5);  view_64 = None
    slice_62 = torch.ops.aten.slice.Tensor(view_63, 2, 25, 50)
    view_65 = torch.ops.aten.view.default(slice_62, [1, 2, 5, 5]);  slice_62 = None
    gt_18 = torch.ops.aten.gt.Scalar(view_65, 0.5);  view_65 = None
    slice_63 = torch.ops.aten.slice.Tensor(view_63, 2, 50, 55)
    ge_7 = torch.ops.aten.ge.Scalar(slice_63, 0.999);  slice_63 = None
    bitwise_not_15 = torch.ops.aten.bitwise_not.default(gt_17)
    sum_37 = torch.ops.aten.sum.dim_IntList(bitwise_not_15, [-1]);  bitwise_not_15 = None
    _tensor_constant1_2 = self._tensor_constant1
    expand_28 = torch.ops.aten.expand.default(_tensor_constant1_2, [1, 2, -1, -1]);  _tensor_constant1_2 = None
    gather_7 = torch.ops.aten.gather.default(gt_17, -1, expand_28);  expand_28 = None
    bitwise_not_16 = torch.ops.aten.bitwise_not.default(gather_7);  gather_7 = None
    any_7 = torch.ops.aten.any.dim(gt_18, -1, True)
    bitwise_not_17 = torch.ops.aten.bitwise_not.default(any_7);  any_7 = None
    bitwise_or_2 = torch.ops.aten.bitwise_or.Tensor(gt_18, bitwise_not_17);  bitwise_not_17 = None
    bitwise_and_12 = torch.ops.aten.bitwise_and.Tensor(bitwise_not_16, bitwise_or_2);  bitwise_not_16 = bitwise_or_2 = None
    any_8 = torch.ops.aten.any.dim(bitwise_and_12, -1);  bitwise_and_12 = None
    eq_20 = torch.ops.aten.eq.Scalar(sum_37, 1)
    bitwise_and_13 = torch.ops.aten.bitwise_and.Tensor(ge_7, eq_20);  eq_20 = None
    bitwise_and_14 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_13, any_8);  bitwise_and_13 = any_8 = None
    unsqueeze_92 = torch.ops.aten.unsqueeze.default(ge_7, 3)
    bitwise_and_15 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_92, gt_18);  unsqueeze_92 = gt_18 = None
    _tensor_constant2_1 = self._tensor_constant2
    expand_29 = torch.ops.aten.expand.default(_tensor_constant2_1, [1, 2, -1, -1]);  _tensor_constant2_1 = None
    gather_8 = torch.ops.aten.gather.default(bitwise_and_15, -1, expand_29);  bitwise_and_15 = expand_29 = None
    bitwise_or_3 = torch.ops.aten.bitwise_or.Tensor(gt_17, gather_8);  gt_17 = gather_8 = None
    bitwise_not_18 = torch.ops.aten.bitwise_not.default(bitwise_or_3)
    sum_38 = torch.ops.aten.sum.dim_IntList(bitwise_not_18, [-1]);  bitwise_not_18 = None
    eq_21 = torch.ops.aten.eq.Scalar(sum_38, 0)
    any_9 = torch.ops.aten.any.dims(eq_21, [1, 2]);  eq_21 = None
    eq_22 = torch.ops.aten.eq.Scalar(sum_38, 0)
    sum_39 = torch.ops.aten.sum.dim_IntList(eq_22, [-1]);  eq_22 = None
    mul_73 = torch.ops.aten.mul.Tensor(sum_39, 2);  sum_39 = None
    all_3 = torch.ops.aten.all.dim(bitwise_or_3, -2)
    sum_40 = torch.ops.aten.sum.dim_IntList(all_3, [-1]);  all_3 = None
    mul_74 = torch.ops.aten.mul.Tensor(sum_40, 7);  sum_40 = None
    add_50 = torch.ops.aten.add.Tensor(mul_73, mul_74);  mul_73 = mul_74 = None
    _tensor_constant1_3 = self._tensor_constant1
    expand_30 = torch.ops.aten.expand.default(_tensor_constant1_3, [1, 2, -1, -1]);  _tensor_constant1_3 = None
    gather_9 = torch.ops.aten.gather.default(bitwise_or_3, -1, expand_30);  bitwise_or_3 = expand_30 = None
    all_4 = torch.ops.aten.all.dim(gather_9, -2);  gather_9 = None
    sum_41 = torch.ops.aten.sum.dim_IntList(all_4, [-1]);  all_4 = None
    mul_75 = torch.ops.aten.mul.Tensor(sum_41, 10);  sum_41 = None
    add_51 = torch.ops.aten.add.Tensor(add_50, mul_75);  add_50 = mul_75 = None
    select_56 = torch.ops.aten.select.int(view_63, 2, 60);  view_63 = None
    mul_76 = torch.ops.aten.mul.Tensor(select_56, 7);  select_56 = None
    round_10 = torch.ops.aten.round.default(mul_76);  mul_76 = None
    _to_copy_26 = torch.ops.aten._to_copy.default(round_10, dtype = torch.int64);  round_10 = None
    clamp_4 = torch.ops.aten.clamp.default(_to_copy_26, 0, 7);  _to_copy_26 = None
    _tensor_constant3_1 = self._tensor_constant3
    index_11 = torch.ops.aten.index.Tensor(_tensor_constant3_1, [clamp_4]);  _tensor_constant3_1 = clamp_4 = None
    _to_copy_27 = torch.ops.aten._to_copy.default(sum_37, dtype = torch.float32);  sum_37 = None
    div_42 = torch.ops.aten.div.Tensor(_to_copy_27, 5);  _to_copy_27 = None
    _to_copy_28 = torch.ops.aten._to_copy.default(ge_7, dtype = torch.float32);  ge_7 = None
    _to_copy_29 = torch.ops.aten._to_copy.default(sum_38, dtype = torch.float32);  sum_38 = None
    div_43 = torch.ops.aten.div.Tensor(_to_copy_29, 5);  _to_copy_29 = None
    _to_copy_30 = torch.ops.aten._to_copy.default(bitwise_and_14, dtype = torch.float32);  bitwise_and_14 = None
    unsqueeze_93 = torch.ops.aten.unsqueeze.default(add_51, 2);  add_51 = None
    _to_copy_31 = torch.ops.aten._to_copy.default(unsqueeze_93, dtype = torch.float32);  unsqueeze_93 = None
    div_44 = torch.ops.aten.div.Tensor(_to_copy_31, 95);  _to_copy_31 = None
    unsqueeze_94 = torch.ops.aten.unsqueeze.default(index_11, 2);  index_11 = None
    div_45 = torch.ops.aten.div.Tensor(unsqueeze_94, 14);  unsqueeze_94 = None
    cat_28 = torch.ops.aten.cat.default([div_42, _to_copy_28, div_43, _to_copy_30, div_44, div_45], -1);  div_42 = _to_copy_28 = div_43 = _to_copy_30 = div_44 = div_45 = None
    view_66 = torch.ops.aten.view.default(cat_28, [1, 44]);  cat_28 = None
    unsqueeze_95 = torch.ops.aten.unsqueeze.default(any_9, 1);  any_9 = None
    _to_copy_32 = torch.ops.aten._to_copy.default(unsqueeze_95, dtype = torch.float32);  unsqueeze_95 = None
    cat_29 = torch.ops.aten.cat.default([view_66, _to_copy_32], -1);  view_66 = _to_copy_32 = None
    slice_64 = torch.ops.aten.slice.Tensor(x_1, 1, 25, 9223372036854775807)
    cat_30 = torch.ops.aten.cat.default([slice_64, cat_29], 1);  slice_64 = cat_29 = None
    _param_constant101 = self._param_constant101
    t_41 = torch.ops.aten.t.default(_param_constant101);  _param_constant101 = None
    _param_constant102 = self._param_constant102
    addmm_40 = torch.ops.aten.addmm.default(_param_constant102, cat_30, t_41);  _param_constant102 = cat_30 = t_41 = None
    slice_65 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 25)
    mul_77 = torch.ops.aten.mul.Tensor(slice_65, 20);  slice_65 = None
    round_11 = torch.ops.aten.round.default(mul_77);  mul_77 = None
    view_67 = torch.ops.aten.view.default(round_11, [-1, 5, 5]);  round_11 = None
    _tensor_constant16 = self._tensor_constant16
    mul_78 = torch.ops.aten.mul.Tensor(view_67, _tensor_constant16);  view_67 = _tensor_constant16 = None
    sum_42 = torch.ops.aten.sum.dim_IntList(mul_78, [-1]);  mul_78 = None
    _to_copy_33 = torch.ops.aten._to_copy.default(sum_42, dtype = torch.int64);  sum_42 = None
    _tensor_constant17 = self._tensor_constant17
    index_12 = torch.ops.aten.index.Tensor(_tensor_constant17, [_to_copy_33]);  _tensor_constant17 = _to_copy_33 = None
    _param_constant103 = self._param_constant103
    embedding = torch.ops.aten.embedding.default(_param_constant103, index_12);  _param_constant103 = index_12 = None
    mean_1 = torch.ops.aten.mean.dim(embedding, [1]);  embedding = None
    add_52 = torch.ops.aten.add.Tensor(addmm_40, mean_1);  addmm_40 = mean_1 = None
    silu_19 = torch.ops.aten.silu.default(add_52);  add_52 = None
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(silu_19, [256], None, None, 1e-05)
    getitem_30 = native_layer_norm_9[0]
    getitem_31 = native_layer_norm_9[1];  getitem_31 = None
    getitem_32 = native_layer_norm_9[2];  native_layer_norm_9 = getitem_32 = None
    _param_constant104 = self._param_constant104
    t_42 = torch.ops.aten.t.default(_param_constant104);  _param_constant104 = None
    _param_constant105 = self._param_constant105
    addmm_41 = torch.ops.aten.addmm.default(_param_constant105, getitem_30, t_42);  _param_constant105 = getitem_30 = t_42 = None
    silu_20 = torch.ops.aten.silu.default(addmm_41);  addmm_41 = None
    _param_constant106 = self._param_constant106
    t_43 = torch.ops.aten.t.default(_param_constant106);  _param_constant106 = None
    _param_constant107 = self._param_constant107
    addmm_42 = torch.ops.aten.addmm.default(_param_constant107, silu_20, t_43);  _param_constant107 = silu_20 = t_43 = None
    add_53 = torch.ops.aten.add.Tensor(silu_19, addmm_42);  silu_19 = addmm_42 = None
    native_layer_norm_10 = torch.ops.aten.native_layer_norm.default(add_53, [256], None, None, 1e-05)
    getitem_33 = native_layer_norm_10[0]
    getitem_34 = native_layer_norm_10[1];  getitem_34 = None
    getitem_35 = native_layer_norm_10[2];  native_layer_norm_10 = getitem_35 = None
    _param_constant108 = self._param_constant108
    t_44 = torch.ops.aten.t.default(_param_constant108);  _param_constant108 = None
    _param_constant109 = self._param_constant109
    addmm_43 = torch.ops.aten.addmm.default(_param_constant109, getitem_33, t_44);  _param_constant109 = getitem_33 = t_44 = None
    silu_21 = torch.ops.aten.silu.default(addmm_43);  addmm_43 = None
    _param_constant110 = self._param_constant110
    t_45 = torch.ops.aten.t.default(_param_constant110);  _param_constant110 = None
    _param_constant111 = self._param_constant111
    addmm_44 = torch.ops.aten.addmm.default(_param_constant111, silu_21, t_45);  _param_constant111 = silu_21 = t_45 = None
    add_54 = torch.ops.aten.add.Tensor(add_53, addmm_44);  add_53 = addmm_44 = None
    native_layer_norm_11 = torch.ops.aten.native_layer_norm.default(add_54, [256], None, None, 1e-05)
    getitem_36 = native_layer_norm_11[0]
    getitem_37 = native_layer_norm_11[1];  getitem_37 = None
    getitem_38 = native_layer_norm_11[2];  native_layer_norm_11 = getitem_38 = None
    _param_constant112 = self._param_constant112
    t_46 = torch.ops.aten.t.default(_param_constant112);  _param_constant112 = None
    _param_constant113 = self._param_constant113
    addmm_45 = torch.ops.aten.addmm.default(_param_constant113, getitem_36, t_46);  _param_constant113 = getitem_36 = t_46 = None
    silu_22 = torch.ops.aten.silu.default(addmm_45);  addmm_45 = None
    _param_constant114 = self._param_constant114
    t_47 = torch.ops.aten.t.default(_param_constant114);  _param_constant114 = None
    _param_constant115 = self._param_constant115
    addmm_46 = torch.ops.aten.addmm.default(_param_constant115, silu_22, t_47);  _param_constant115 = silu_22 = t_47 = None
    add_55 = torch.ops.aten.add.Tensor(add_54, addmm_46);  add_54 = addmm_46 = None
    native_layer_norm_12 = torch.ops.aten.native_layer_norm.default(add_55, [256], None, None, 1e-05)
    getitem_39 = native_layer_norm_12[0]
    getitem_40 = native_layer_norm_12[1];  getitem_40 = None
    getitem_41 = native_layer_norm_12[2];  native_layer_norm_12 = getitem_41 = None
    _param_constant116 = self._param_constant116
    t_48 = torch.ops.aten.t.default(_param_constant116);  _param_constant116 = None
    _param_constant117 = self._param_constant117
    addmm_47 = torch.ops.aten.addmm.default(_param_constant117, getitem_39, t_48);  _param_constant117 = getitem_39 = t_48 = None
    silu_23 = torch.ops.aten.silu.default(addmm_47);  addmm_47 = None
    _param_constant118 = self._param_constant118
    t_49 = torch.ops.aten.t.default(_param_constant118);  _param_constant118 = None
    _param_constant119 = self._param_constant119
    addmm_48 = torch.ops.aten.addmm.default(_param_constant119, silu_23, t_49);  _param_constant119 = silu_23 = t_49 = None
    add_56 = torch.ops.aten.add.Tensor(add_55, addmm_48);  add_55 = addmm_48 = None
    native_layer_norm_13 = torch.ops.aten.native_layer_norm.default(add_56, [256], None, None, 1e-05);  add_56 = None
    getitem_42 = native_layer_norm_13[0]
    getitem_43 = native_layer_norm_13[1];  getitem_43 = None
    getitem_44 = native_layer_norm_13[2];  native_layer_norm_13 = getitem_44 = None
    _param_constant120 = self._param_constant120
    t_50 = torch.ops.aten.t.default(_param_constant120);  _param_constant120 = None
    _param_constant121 = self._param_constant121
    addmm_49 = torch.ops.aten.addmm.default(_param_constant121, getitem_42, t_50);  _param_constant121 = t_50 = None
    silu_24 = torch.ops.aten.silu.default(addmm_49);  addmm_49 = None
    native_layer_norm_14 = torch.ops.aten.native_layer_norm.default(silu_24, [160], None, None, 1e-05)
    getitem_45 = native_layer_norm_14[0]
    getitem_46 = native_layer_norm_14[1];  getitem_46 = None
    getitem_47 = native_layer_norm_14[2];  native_layer_norm_14 = getitem_47 = None
    _param_constant122 = self._param_constant122
    t_51 = torch.ops.aten.t.default(_param_constant122);  _param_constant122 = None
    _param_constant123 = self._param_constant123
    addmm_50 = torch.ops.aten.addmm.default(_param_constant123, getitem_45, t_51);  _param_constant123 = getitem_45 = t_51 = None
    silu_25 = torch.ops.aten.silu.default(addmm_50);  addmm_50 = None
    _param_constant124 = self._param_constant124
    t_52 = torch.ops.aten.t.default(_param_constant124);  _param_constant124 = None
    _param_constant125 = self._param_constant125
    addmm_51 = torch.ops.aten.addmm.default(_param_constant125, silu_25, t_52);  _param_constant125 = silu_25 = t_52 = None
    add_57 = torch.ops.aten.add.Tensor(silu_24, addmm_51);  silu_24 = addmm_51 = None
    cat_31 = torch.ops.aten.cat.default([getitem_42, add_57], 1);  add_57 = None
    _param_constant126 = self._param_constant126
    t_53 = torch.ops.aten.t.default(_param_constant126);  _param_constant126 = None
    _param_constant127 = self._param_constant127
    addmm_52 = torch.ops.aten.addmm.default(_param_constant127, cat_31, t_53);  _param_constant127 = cat_31 = t_53 = None
    slice_66 = torch.ops.aten.slice.Tensor(x_1, 1, 168, 169)
    gt_19 = torch.ops.aten.gt.Scalar(slice_66, 0.5);  slice_66 = None
    slice_67 = torch.ops.aten.slice.Tensor(addmm_52, 1, 3, 9223372036854775807)
    slice_68 = torch.ops.aten.slice.Tensor(addmm_52, 1, 0, 3);  addmm_52 = None
    where_9 = torch.ops.aten.where.self(gt_19, slice_67, slice_68);  gt_19 = slice_67 = slice_68 = None
    _softmax = torch.ops.aten._softmax.default(where_9, 1, False);  where_9 = None
    mul_79 = torch.ops.aten.mul.Tensor(_softmax, 0.95);  _softmax = None
    _softmax_1 = torch.ops.aten._softmax.default(add_49, 1, False);  add_49 = None
    mul_80 = torch.ops.aten.mul.Tensor(_softmax_1, 0.05);  _softmax_1 = None
    add_58 = torch.ops.aten.add.Tensor(mul_79, mul_80);  mul_79 = mul_80 = None
    clamp_min_6 = torch.ops.aten.clamp_min.default(add_58, 1e-12);  add_58 = None
    log = torch.ops.aten.log.default(clamp_min_6);  clamp_min_6 = None
    mul_81 = torch.ops.aten.mul.Tensor(add_48, 0.1);  add_48 = None
    slice_69 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 25)
    mul_82 = torch.ops.aten.mul.Tensor(slice_69, 20);  slice_69 = None
    round_12 = torch.ops.aten.round.default(mul_82);  mul_82 = None
    view_68 = torch.ops.aten.view.default(round_12, [-1, 5, 5]);  round_12 = None
    _tensor_constant16_1 = self._tensor_constant16
    mul_83 = torch.ops.aten.mul.Tensor(view_68, _tensor_constant16_1);  view_68 = _tensor_constant16_1 = None
    sum_43 = torch.ops.aten.sum.dim_IntList(mul_83, [-1]);  mul_83 = None
    _to_copy_34 = torch.ops.aten._to_copy.default(sum_43, dtype = torch.int64);  sum_43 = None
    _tensor_constant17_1 = self._tensor_constant17
    index_13 = torch.ops.aten.index.Tensor(_tensor_constant17_1, [_to_copy_34]);  _tensor_constant17_1 = _to_copy_34 = None
    _param_constant128 = self._param_constant128
    t_54 = torch.ops.aten.t.default(_param_constant128);  _param_constant128 = None
    _param_constant129 = self._param_constant129
    addmm_53 = torch.ops.aten.addmm.default(_param_constant129, getitem_42, t_54);  _param_constant129 = t_54 = None
    unsqueeze_96 = torch.ops.aten.unsqueeze.default(addmm_53, 1);  addmm_53 = None
    _param_constant130 = self._param_constant130
    embedding_1 = torch.ops.aten.embedding.default(_param_constant130, index_13);  _param_constant130 = index_13 = None
    add_59 = torch.ops.aten.add.Tensor(unsqueeze_96, embedding_1);  unsqueeze_96 = embedding_1 = None
    silu_26 = torch.ops.aten.silu.default(add_59);  add_59 = None
    view_69 = torch.ops.aten.view.default(silu_26, [5, 128]);  silu_26 = None
    _param_constant131 = self._param_constant131
    t_55 = torch.ops.aten.t.default(_param_constant131);  _param_constant131 = None
    _param_constant132 = self._param_constant132
    addmm_54 = torch.ops.aten.addmm.default(_param_constant132, view_69, t_55);  _param_constant132 = view_69 = t_55 = None
    view_70 = torch.ops.aten.view.default(addmm_54, [1, 5, 30]);  addmm_54 = None
    _param_constant133 = self._param_constant133
    t_56 = torch.ops.aten.t.default(_param_constant133);  _param_constant133 = None
    _param_constant134 = self._param_constant134
    addmm_55 = torch.ops.aten.addmm.default(_param_constant134, getitem_42, t_56);  _param_constant134 = t_56 = None
    unsqueeze_97 = torch.ops.aten.unsqueeze.default(addmm_55, 1);  addmm_55 = None
    add_60 = torch.ops.aten.add.Tensor(view_70, unsqueeze_97);  view_70 = unsqueeze_97 = None
    view_71 = torch.ops.aten.view.default(add_60, [1, 150]);  add_60 = None
    _param_constant135 = self._param_constant135
    t_57 = torch.ops.aten.t.default(_param_constant135);  _param_constant135 = None
    _param_constant136 = self._param_constant136
    addmm_56 = torch.ops.aten.addmm.default(_param_constant136, getitem_42, t_57);  _param_constant136 = t_57 = None
    cat_32 = torch.ops.aten.cat.default([view_71, addmm_56], 1);  view_71 = addmm_56 = None
    mul_84 = torch.ops.aten.mul.Tensor(cat_32, 0.9);  cat_32 = None
    add_61 = torch.ops.aten.add.Tensor(mul_81, mul_84);  mul_81 = mul_84 = None
    select_57 = torch.ops.aten.select.int(stack_3, 1, 0)
    slice_70 = torch.ops.aten.slice.Tensor(select_57, 3, 0, 1);  select_57 = None
    squeeze_1 = torch.ops.aten.squeeze.dim(slice_70, -1);  slice_70 = None
    gt_20 = torch.ops.aten.gt.Scalar(squeeze_1, 0.5);  squeeze_1 = None
    select_58 = torch.ops.aten.select.int(sub_6, 1, 0);  sub_6 = None
    gt_21 = torch.ops.aten.gt.Scalar(select_58, 0);  select_58 = None
    bitwise_and_16 = torch.ops.aten.bitwise_and.Tensor(gt_20, gt_21);  gt_20 = gt_21 = None
    transpose_13 = torch.ops.aten.transpose.int(bitwise_and_16, 1, 2)
    slice_71 = torch.ops.aten.slice.Tensor(bitwise_and_16, 2, 0, 1);  bitwise_and_16 = None
    ones_like_2 = torch.ops.aten.ones_like.default(slice_71, pin_memory = False);  slice_71 = None
    cat_33 = torch.ops.aten.cat.default([transpose_13, ones_like_2], -1);  transpose_13 = ones_like_2 = None
    gt_22 = torch.ops.aten.gt.Scalar(mul_34, 0);  mul_34 = None
    unsqueeze_98 = torch.ops.aten.unsqueeze.default(gt_22, -1);  gt_22 = None
    unsqueeze_99 = torch.ops.aten.unsqueeze.default(cat_33, 1);  cat_33 = None
    bitwise_and_17 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_98, unsqueeze_99);  unsqueeze_98 = unsqueeze_99 = None
    view_72 = torch.ops.aten.view.default(bitwise_and_17, [1, 180]);  bitwise_and_17 = None
    bitwise_not_19 = torch.ops.aten.bitwise_not.default(view_72)
    masked_fill_9 = torch.ops.aten.masked_fill.Scalar(add_61, bitwise_not_19, -1000000000.0);  bitwise_not_19 = None
    _softmax_2 = torch.ops.aten._softmax.default(masked_fill_9, 1, False)
    mul_85 = torch.ops.aten.mul.Tensor(_softmax_2, view_72);  _softmax_2 = None
    _log_softmax = torch.ops.aten._log_softmax.default(masked_fill_9, 1, False);  masked_fill_9 = None
    amax_12 = torch.ops.aten.amax.default(mul_85, [1])
    mul_86 = torch.ops.aten.mul.Tensor(mul_85, _log_softmax)
    sum_44 = torch.ops.aten.sum.dim_IntList(mul_86, [1]);  mul_86 = None
    neg_8 = torch.ops.aten.neg.default(sum_44);  sum_44 = None
    div_46 = torch.ops.aten.div.Tensor(neg_8, 4);  neg_8 = None
    _to_copy_35 = torch.ops.aten._to_copy.default(view_72, dtype = torch.float32)
    sum_45 = torch.ops.aten.sum.dim_IntList(_to_copy_35, [1]);  _to_copy_35 = None
    div_47 = torch.ops.aten.div.Tensor(sum_45, 50);  sum_45 = None
    select_59 = torch.ops.aten.select.int(log, 1, 0)
    exp = torch.ops.aten.exp.default(select_59);  select_59 = None
    select_60 = torch.ops.aten.select.int(log, 1, 2)
    exp_1 = torch.ops.aten.exp.default(select_60);  select_60 = None
    sub_17 = torch.ops.aten.sub.Tensor(exp, exp_1);  exp = exp_1 = None
    stack_5 = torch.ops.aten.stack.default([amax_12, div_46, div_47, sub_17], 1);  amax_12 = div_46 = div_47 = sub_17 = None
    clamp_5 = torch.ops.aten.clamp.default(_log_softmax, -10, 0);  _log_softmax = None
    div_48 = torch.ops.aten.div.Tensor(clamp_5, 5);  clamp_5 = None
    _to_copy_36 = torch.ops.aten._to_copy.default(view_72, dtype = torch.float32)
    view_73 = torch.ops.aten.view.default(div_48, [1, 6, 5, 6]);  div_48 = None
    view_74 = torch.ops.aten.view.default(mul_85, [1, 6, 5, 6])
    view_75 = torch.ops.aten.view.default(_to_copy_36, [1, 6, 5, 6]);  _to_copy_36 = None
    cat_34 = torch.ops.aten.cat.default([view_73, view_74, view_75], 3);  view_73 = view_74 = view_75 = None
    cat_35 = torch.ops.aten.cat.default([cat_26, cat_34], 3);  cat_34 = None
    view_76 = torch.ops.aten.view.default(cat_35, [30, 65]);  cat_35 = None
    _param_constant137 = self._param_constant137
    t_58 = torch.ops.aten.t.default(_param_constant137);  _param_constant137 = None
    _param_constant138 = self._param_constant138
    addmm_57 = torch.ops.aten.addmm.default(_param_constant138, view_76, t_58);  _param_constant138 = view_76 = t_58 = None
    view_77 = torch.ops.aten.view.default(addmm_57, [1, 6, 5, 64]);  addmm_57 = None
    silu_27 = torch.ops.aten.silu.default(view_77);  view_77 = None
    view_78 = torch.ops.aten.view.default(silu_27, [30, 64]);  silu_27 = None
    _param_constant139 = self._param_constant139
    t_59 = torch.ops.aten.t.default(_param_constant139);  _param_constant139 = None
    _param_constant140 = self._param_constant140
    addmm_58 = torch.ops.aten.addmm.default(_param_constant140, view_78, t_59);  _param_constant140 = view_78 = t_59 = None
    view_79 = torch.ops.aten.view.default(addmm_58, [1, 6, 5, 32]);  addmm_58 = None
    silu_28 = torch.ops.aten.silu.default(view_79);  view_79 = None
    view_80 = torch.ops.aten.view.default(view_72, [1, 6, 5, 6])
    any_10 = torch.ops.aten.any.dim(view_80, -1, True);  view_80 = None
    mul_87 = torch.ops.aten.mul.Tensor(silu_28, any_10)
    sum_46 = torch.ops.aten.sum.dim_IntList(mul_87, [1, 2]);  mul_87 = None
    sum_47 = torch.ops.aten.sum.dim_IntList(any_10, [1, 2])
    clamp_min_7 = torch.ops.aten.clamp_min.default(sum_47, 1);  sum_47 = None
    div_49 = torch.ops.aten.div.Tensor(sum_46, clamp_min_7);  sum_46 = clamp_min_7 = None
    view_81 = torch.ops.aten.view.default(mul_85, [1, 6, 5, 6]);  mul_85 = None
    sum_48 = torch.ops.aten.sum.dim_IntList(view_81, [-1], True);  view_81 = None
    mul_88 = torch.ops.aten.mul.Tensor(silu_28, sum_48);  sum_48 = None
    sum_49 = torch.ops.aten.sum.dim_IntList(mul_88, [1, 2]);  mul_88 = None
    mul_89 = torch.ops.aten.mul.Tensor(silu_28, any_10);  silu_28 = any_10 = None
    amax_13 = torch.ops.aten.amax.default(mul_89, [1, 2]);  mul_89 = None
    cat_36 = torch.ops.aten.cat.default([div_49, sum_49, amax_13], 1);  div_49 = sum_49 = amax_13 = None
    view_82 = torch.ops.aten.view.default(stack_2, [1, 24])
    cat_37 = torch.ops.aten.cat.default([getitem_42, view_82, stack_5, cat_36], 1);  view_82 = stack_5 = cat_36 = None
    _param_constant141 = self._param_constant141
    t_60 = torch.ops.aten.t.default(_param_constant141);  _param_constant141 = None
    _param_constant142 = self._param_constant142
    addmm_59 = torch.ops.aten.addmm.default(_param_constant142, cat_37, t_60);  _param_constant142 = cat_37 = t_60 = None
    silu_29 = torch.ops.aten.silu.default(addmm_59);  addmm_59 = None
    _param_constant143 = self._param_constant143
    t_61 = torch.ops.aten.t.default(_param_constant143);  _param_constant143 = None
    _param_constant144 = self._param_constant144
    addmm_60 = torch.ops.aten.addmm.default(_param_constant144, silu_29, t_61);  _param_constant144 = silu_29 = t_61 = None
    silu_30 = torch.ops.aten.silu.default(addmm_60);  addmm_60 = None
    _param_constant145 = self._param_constant145
    t_62 = torch.ops.aten.t.default(_param_constant145);  _param_constant145 = None
    _param_constant146 = self._param_constant146
    addmm_61 = torch.ops.aten.addmm.default(_param_constant146, silu_30, t_62);  _param_constant146 = silu_30 = t_62 = None
    div_50 = torch.ops.aten.div.Tensor(addmm_61, 1.5);  addmm_61 = None
    tanh = torch.ops.aten.tanh.default(div_50);  div_50 = None
    mul_90 = torch.ops.aten.mul.Tensor(tanh, 1.5);  tanh = None
    _tensor_constant18 = self._tensor_constant18
    mul_91 = torch.ops.aten.mul.Tensor(mul_90, _tensor_constant18);  mul_90 = _tensor_constant18 = None
    any_11 = torch.ops.aten.any.dim(view_72, 1, True)
    mul_92 = torch.ops.aten.mul.Tensor(mul_91, any_11);  mul_91 = any_11 = None
    mul_93 = torch.ops.aten.mul.Tensor(mul_92, 0.5);  mul_92 = None
    add_62 = torch.ops.aten.add.Tensor(log, mul_93);  log = mul_93 = None
    view_83 = torch.ops.aten.view.default(view_72, [1, 30, 6])
    any_12 = torch.ops.aten.any.dim(view_83, -1);  view_83 = None
    sum_50 = torch.ops.aten.sum.dim_IntList(any_12, [1], True)
    gt_23 = torch.ops.aten.gt.Scalar(sum_50, 0)
    le_1 = torch.ops.aten.le.Scalar(sum_50, 3)
    bitwise_and_18 = torch.ops.aten.bitwise_and.Tensor(gt_23, le_1);  gt_23 = le_1 = None
    _to_copy_37 = torch.ops.aten._to_copy.default(any_12, dtype = torch.float32);  any_12 = None
    topk = torch.ops.aten.topk.default(_to_copy_37, 3, 1, True, False);  _to_copy_37 = None
    getitem_48 = topk[0];  getitem_48 = None
    getitem_49 = topk[1];  topk = None
    permute = torch.ops.aten.permute.default(stack_3, [0, 3, 1, 2, 4])
    clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
    _unsafe_view_1 = torch.ops.aten._unsafe_view.default(clone, [1, 5, 100]);  clone = None
    remainder = torch.ops.aten.remainder.Scalar(getitem_49, 5)
    unsqueeze_100 = torch.ops.aten.unsqueeze.default(remainder, -1);  remainder = None
    expand_31 = torch.ops.aten.expand.default(unsqueeze_100, [-1, -1, 100]);  unsqueeze_100 = None
    gather_10 = torch.ops.aten.gather.default(_unsafe_view_1, 1, expand_31);  _unsafe_view_1 = expand_31 = None
    view_84 = torch.ops.aten.view.default(cat_26, [1, 30, 47])
    unsqueeze_101 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_32 = torch.ops.aten.expand.default(unsqueeze_101, [-1, -1, 47]);  unsqueeze_101 = None
    gather_11 = torch.ops.aten.gather.default(view_84, 1, expand_32);  view_84 = expand_32 = None
    view_85 = torch.ops.aten.view.default(view_72, [1, 30, 6])
    unsqueeze_102 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_33 = torch.ops.aten.expand.default(unsqueeze_102, [-1, -1, 6]);  unsqueeze_102 = None
    gather_12 = torch.ops.aten.gather.default(view_85, 1, expand_33);  view_85 = expand_33 = None
    view_86 = torch.ops.aten.view.default(add_61, [1, 30, 6])
    unsqueeze_103 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_34 = torch.ops.aten.expand.default(unsqueeze_103, [-1, -1, 6]);  unsqueeze_103 = None
    gather_13 = torch.ops.aten.gather.default(view_86, 1, expand_34);  view_86 = expand_34 = None
    bitwise_not_20 = torch.ops.aten.bitwise_not.default(gather_12)
    masked_fill_10 = torch.ops.aten.masked_fill.Scalar(gather_13, bitwise_not_20, -1000000000.0);  gather_13 = bitwise_not_20 = None
    view_87 = torch.ops.aten.view.default(masked_fill_10, [1, 18]);  masked_fill_10 = None
    _log_softmax_1 = torch.ops.aten._log_softmax.default(view_87, 1, False);  view_87 = None
    view_88 = torch.ops.aten.view.default(_log_softmax_1, [1, 3, 6]);  _log_softmax_1 = None
    exp_2 = torch.ops.aten.exp.default(view_88)
    mul_94 = torch.ops.aten.mul.Tensor(exp_2, gather_12);  exp_2 = None
    _to_copy_38 = torch.ops.aten._to_copy.default(gather_12, dtype = torch.float32)
    clamp_6 = torch.ops.aten.clamp.default(view_88, -10.0, 0.0)
    div_51 = torch.ops.aten.div.Tensor(clamp_6, 5.0);  clamp_6 = None
    cat_38 = torch.ops.aten.cat.default([gather_11, gather_10, _to_copy_38, mul_94, div_51], -1);  gather_11 = gather_10 = _to_copy_38 = div_51 = None
    view_89 = torch.ops.aten.view.default(stack_2, [1, 24])
    _softmax_3 = torch.ops.aten._softmax.default(add_62, 1, False)
    _to_copy_39 = torch.ops.aten._to_copy.default(sum_50, dtype = torch.float32);  sum_50 = None
    div_52 = torch.ops.aten.div.Tensor(_to_copy_39, 3.0);  _to_copy_39 = None
    amax_14 = torch.ops.aten.amax.default(mul_94, [1, 2])
    unsqueeze_104 = torch.ops.aten.unsqueeze.default(amax_14, 1);  amax_14 = None
    mul_95 = torch.ops.aten.mul.Tensor(mul_94, view_88);  view_88 = None
    sum_51 = torch.ops.aten.sum.dim_IntList(mul_95, [1, 2]);  mul_95 = None
    unsqueeze_105 = torch.ops.aten.unsqueeze.default(sum_51, 1);  sum_51 = None
    neg_9 = torch.ops.aten.neg.default(unsqueeze_105);  unsqueeze_105 = None
    div_53 = torch.ops.aten.div.Tensor(neg_9, 3);  neg_9 = None
    cat_39 = torch.ops.aten.cat.default([getitem_42, view_89, _softmax_3, div_52, unsqueeze_104, div_53], -1);  view_89 = _softmax_3 = div_52 = unsqueeze_104 = div_53 = None
    any_13 = torch.ops.aten.any.dim(gather_12, 2, True)
    view_90 = torch.ops.aten.view.default(cat_38, [3, 165])
    _param_constant147 = self._param_constant147
    t_63 = torch.ops.aten.t.default(_param_constant147);  _param_constant147 = None
    _param_constant148 = self._param_constant148
    addmm_62 = torch.ops.aten.addmm.default(_param_constant148, view_90, t_63);  _param_constant148 = view_90 = t_63 = None
    view_91 = torch.ops.aten.view.default(addmm_62, [1, 3, 112]);  addmm_62 = None
    silu_31 = torch.ops.aten.silu.default(view_91);  view_91 = None
    view_92 = torch.ops.aten.view.default(silu_31, [3, 112]);  silu_31 = None
    _param_constant149 = self._param_constant149
    t_64 = torch.ops.aten.t.default(_param_constant149);  _param_constant149 = None
    _param_constant150 = self._param_constant150
    addmm_63 = torch.ops.aten.addmm.default(_param_constant150, view_92, t_64);  _param_constant150 = view_92 = t_64 = None
    view_93 = torch.ops.aten.view.default(addmm_63, [1, 3, 64]);  addmm_63 = None
    silu_32 = torch.ops.aten.silu.default(view_93);  view_93 = None
    mul_96 = torch.ops.aten.mul.Tensor(silu_32, any_13);  silu_32 = any_13 = None
    _param_constant151 = self._param_constant151
    t_65 = torch.ops.aten.t.default(_param_constant151);  _param_constant151 = None
    _param_constant152 = self._param_constant152
    addmm_64 = torch.ops.aten.addmm.default(_param_constant152, cat_39, t_65);  _param_constant152 = t_65 = None
    silu_33 = torch.ops.aten.silu.default(addmm_64);  addmm_64 = None
    clone_1 = torch.ops.aten.clone.default(silu_33);  silu_33 = None
    _param_constant153 = self._param_constant153
    t_66 = torch.ops.aten.t.default(_param_constant153);  _param_constant153 = None
    _param_constant154 = self._param_constant154
    addmm_65 = torch.ops.aten.addmm.default(_param_constant154, clone_1, t_66);  _param_constant154 = clone_1 = t_66 = None
    silu_34 = torch.ops.aten.silu.default(addmm_65);  addmm_65 = None
    sum_52 = torch.ops.aten.sum.dim_IntList(mul_94, [-1], True)
    mul_97 = torch.ops.aten.mul.Tensor(mul_96, sum_52);  sum_52 = None
    sum_53 = torch.ops.aten.sum.dim_IntList(mul_97, [1]);  mul_97 = None
    sum_54 = torch.ops.aten.sum.dim_IntList(mul_96, [1])
    amax_15 = torch.ops.aten.amax.default(mul_96, [1])
    cat_40 = torch.ops.aten.cat.default([silu_34, sum_53, sum_54, amax_15], 1);  silu_34 = sum_54 = amax_15 = None
    _param_constant155 = self._param_constant155
    t_67 = torch.ops.aten.t.default(_param_constant155);  _param_constant155 = None
    _param_constant156 = self._param_constant156
    addmm_66 = torch.ops.aten.addmm.default(_param_constant156, cat_40, t_67);  _param_constant156 = cat_40 = t_67 = None
    silu_35 = torch.ops.aten.silu.default(addmm_66);  addmm_66 = None
    _param_constant157 = self._param_constant157
    t_68 = torch.ops.aten.t.default(_param_constant157);  _param_constant157 = None
    _param_constant158 = self._param_constant158
    addmm_67 = torch.ops.aten.addmm.default(_param_constant158, silu_35, t_68);  _param_constant158 = silu_35 = t_68 = None
    silu_36 = torch.ops.aten.silu.default(addmm_67);  addmm_67 = None
    unsqueeze_106 = torch.ops.aten.unsqueeze.default(silu_36, 1)
    expand_35 = torch.ops.aten.expand.default(unsqueeze_106, [-1, 3, -1]);  unsqueeze_106 = None
    cat_41 = torch.ops.aten.cat.default([mul_96, expand_35], 2);  mul_96 = expand_35 = None
    view_94 = torch.ops.aten.view.default(cat_41, [3, 128]);  cat_41 = None
    _param_constant159 = self._param_constant159
    t_69 = torch.ops.aten.t.default(_param_constant159);  _param_constant159 = None
    _param_constant160 = self._param_constant160
    addmm_68 = torch.ops.aten.addmm.default(_param_constant160, view_94, t_69);  _param_constant160 = view_94 = t_69 = None
    view_95 = torch.ops.aten.view.default(addmm_68, [1, 3, 64]);  addmm_68 = None
    silu_37 = torch.ops.aten.silu.default(view_95);  view_95 = None
    view_96 = torch.ops.aten.view.default(silu_37, [3, 64]);  silu_37 = None
    _param_constant161 = self._param_constant161
    t_70 = torch.ops.aten.t.default(_param_constant161);  _param_constant161 = None
    _param_constant162 = self._param_constant162
    addmm_69 = torch.ops.aten.addmm.default(_param_constant162, view_96, t_70);  _param_constant162 = view_96 = t_70 = None
    view_97 = torch.ops.aten.view.default(addmm_69, [1, 3, 6]);  addmm_69 = None
    select_61 = torch.ops.aten.select.int(add_62, 1, 0)
    select_62 = torch.ops.aten.select.int(add_62, 1, 2)
    sub_18 = torch.ops.aten.sub.Tensor(select_61, select_62);  select_61 = select_62 = None
    unsqueeze_107 = torch.ops.aten.unsqueeze.default(sub_18, 1);  sub_18 = None
    unsqueeze_108 = torch.ops.aten.unsqueeze.default(unsqueeze_107, 2);  unsqueeze_107 = None
    mul_98 = torch.ops.aten.mul.Tensor(unsqueeze_108, 0.5);  unsqueeze_108 = None
    add_63 = torch.ops.aten.add.Tensor(mul_98, view_97);  mul_98 = view_97 = None
    tanh_1 = torch.ops.aten.tanh.default(add_63);  add_63 = None
    bitwise_not_21 = torch.ops.aten.bitwise_not.default(gather_12)
    masked_fill_11 = torch.ops.aten.masked_fill.Scalar(tanh_1, bitwise_not_21, -1.0);  bitwise_not_21 = None
    amax_16 = torch.ops.aten.amax.default(masked_fill_11, [1, 2]);  masked_fill_11 = None
    mul_99 = torch.ops.aten.mul.Tensor(mul_94, tanh_1)
    sum_55 = torch.ops.aten.sum.dim_IntList(mul_99, [1, 2]);  mul_99 = None
    mul_100 = torch.ops.aten.mul.Tensor(tanh_1, gather_12)
    sum_56 = torch.ops.aten.sum.dim_IntList(mul_100, [1, 2]);  mul_100 = None
    sum_57 = torch.ops.aten.sum.dim_IntList(gather_12, [1, 2])
    clamp_min_8 = torch.ops.aten.clamp_min.default(sum_57, 1);  sum_57 = None
    div_54 = torch.ops.aten.div.Tensor(sum_56, clamp_min_8);  sum_56 = clamp_min_8 = None
    stack_6 = torch.ops.aten.stack.default([amax_16, sum_55, div_54], 1);  amax_16 = sum_55 = div_54 = None
    cat_42 = torch.ops.aten.cat.default([silu_36, sum_53, stack_6], 1);  silu_36 = sum_53 = stack_6 = None
    _param_constant163 = self._param_constant163
    t_71 = torch.ops.aten.t.default(_param_constant163);  _param_constant163 = None
    _param_constant164 = self._param_constant164
    addmm_70 = torch.ops.aten.addmm.default(_param_constant164, cat_42, t_71);  _param_constant164 = cat_42 = t_71 = None
    silu_38 = torch.ops.aten.silu.default(addmm_70);  addmm_70 = None
    _param_constant165 = self._param_constant165
    t_72 = torch.ops.aten.t.default(_param_constant165);  _param_constant165 = None
    _param_constant166 = self._param_constant166
    addmm_71 = torch.ops.aten.addmm.default(_param_constant166, silu_38, t_72);  _param_constant166 = silu_38 = t_72 = None
    div_55 = torch.ops.aten.div.Tensor(addmm_71, 3);  addmm_71 = None
    tanh_2 = torch.ops.aten.tanh.default(div_55);  div_55 = None
    mul_101 = torch.ops.aten.mul.Tensor(tanh_2, 3);  tanh_2 = None
    _tensor_constant19 = self._tensor_constant19
    mul_102 = torch.ops.aten.mul.Tensor(mul_101, _tensor_constant19);  mul_101 = _tensor_constant19 = None
    mul_103 = torch.ops.aten.mul.Tensor(mul_102, bitwise_and_18);  mul_102 = None
    mul_104 = torch.ops.aten.mul.Tensor(mul_103, 0.25);  mul_103 = None
    add_64 = torch.ops.aten.add.Tensor(add_62, mul_104);  add_62 = mul_104 = None
    slice_72 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    view_98 = torch.ops.aten.view.default(slice_72, [-1, 6, 5]);  slice_72 = None
    gt_24 = torch.ops.aten.gt.Scalar(view_98, 0)
    _to_copy_40 = torch.ops.aten._to_copy.default(gt_24, dtype = torch.float32);  gt_24 = None
    sum_58 = torch.ops.aten.sum.dim_IntList(_to_copy_40, [1, 2]);  _to_copy_40 = None
    sum_59 = torch.ops.aten.sum.dim_IntList(view_98, [1])
    mul_105 = torch.ops.aten.mul.Tensor(sum_59, 4);  sum_59 = None
    amax_17 = torch.ops.aten.amax.default(view_98, [1])
    mul_106 = torch.ops.aten.mul.Tensor(amax_17, 4);  amax_17 = None
    select_63 = torch.ops.aten.select.int(view_98, 1, 5)
    mul_107 = torch.ops.aten.mul.Tensor(select_63, 4);  select_63 = None
    slice_73 = torch.ops.aten.slice.Tensor(x_1, 1, 154, 159)
    slice_74 = torch.ops.aten.slice.Tensor(x_1, 1, 159, 164)
    gt_25 = torch.ops.aten.gt.Scalar(view_98, 0);  view_98 = None
    _to_copy_41 = torch.ops.aten._to_copy.default(gt_25, dtype = torch.float32);  gt_25 = None
    sum_60 = torch.ops.aten.sum.dim_IntList(_to_copy_41, [1]);  _to_copy_41 = None
    div_56 = torch.ops.aten.div.Tensor(sum_60, 6.0);  sum_60 = None
    stack_7 = torch.ops.aten.stack.default([mul_105, mul_106, mul_107, slice_73, slice_74, div_56], 2);  mul_105 = mul_106 = mul_107 = slice_73 = slice_74 = div_56 = None
    bitwise_not_22 = torch.ops.aten.bitwise_not.default(view_72)
    masked_fill_12 = torch.ops.aten.masked_fill.Scalar(add_61, bitwise_not_22, -1000000000.0);  bitwise_not_22 = None
    _softmax_4 = torch.ops.aten._softmax.default(masked_fill_12, 1, False);  masked_fill_12 = None
    mul_108 = torch.ops.aten.mul.Tensor(_softmax_4, view_72);  _softmax_4 = None
    view_99 = torch.ops.aten.view.default(mul_108, [1, 6, 5, 6])
    slice_75 = torch.ops.aten.slice.Tensor(view_99, 3, 0, 5)
    sum_61 = torch.ops.aten.sum.dim_IntList(slice_75, [1]);  slice_75 = None
    transpose_14 = torch.ops.aten.transpose.int(sum_61, 1, 2);  sum_61 = None
    amax_18 = torch.ops.aten.amax.default(mul_108, [1])
    clamp_min_9 = torch.ops.aten.clamp_min.default(mul_108, 1e-09)
    log_1 = torch.ops.aten.log.default(clamp_min_9);  clamp_min_9 = None
    mul_109 = torch.ops.aten.mul.Tensor(mul_108, log_1);  mul_108 = log_1 = None
    sum_62 = torch.ops.aten.sum.dim_IntList(mul_109, [1]);  mul_109 = None
    neg_10 = torch.ops.aten.neg.default(sum_62);  sum_62 = None
    div_57 = torch.ops.aten.div.Tensor(neg_10, 4);  neg_10 = None
    _to_copy_42 = torch.ops.aten._to_copy.default(view_72, dtype = torch.float32)
    sum_63 = torch.ops.aten.sum.dim_IntList(_to_copy_42, [1]);  _to_copy_42 = None
    div_58 = torch.ops.aten.div.Tensor(sum_63, 50);  sum_63 = None
    div_59 = torch.ops.aten.div.Tensor(sum_58, 12.0)
    select_64 = torch.ops.aten.select.int(view_99, 1, 5)
    sum_64 = torch.ops.aten.sum.dim_IntList(select_64, [1, 2]);  select_64 = None
    select_65 = torch.ops.aten.select.int(view_99, 3, 5);  view_99 = None
    sum_65 = torch.ops.aten.sum.dim_IntList(select_65, [1, 2]);  select_65 = None
    select_66 = torch.ops.aten.select.int(x_1, 1, 164)
    select_67 = torch.ops.aten.select.int(x_1, 1, 165)
    select_68 = torch.ops.aten.select.int(x_1, 1, 170)
    select_69 = torch.ops.aten.select.int(x_1, 1, 171)
    select_70 = torch.ops.aten.select.int(stack_2, 1, 0)
    select_71 = torch.ops.aten.select.int(select_70, 1, 2);  select_70 = None
    select_72 = torch.ops.aten.select.int(stack_2, 1, 1)
    select_73 = torch.ops.aten.select.int(select_72, 1, 2);  select_72 = None
    sub_19 = torch.ops.aten.sub.Tensor(select_71, select_73);  select_71 = select_73 = None
    select_74 = torch.ops.aten.select.int(stack_2, 1, 0)
    select_75 = torch.ops.aten.select.int(select_74, 1, 7);  select_74 = None
    select_76 = torch.ops.aten.select.int(stack_2, 1, 1)
    select_77 = torch.ops.aten.select.int(select_76, 1, 7);  select_76 = None
    sub_20 = torch.ops.aten.sub.Tensor(select_75, select_77);  select_75 = select_77 = None
    select_78 = torch.ops.aten.select.int(stack_2, 1, 0)
    select_79 = torch.ops.aten.select.int(select_78, 1, 8);  select_78 = None
    select_80 = torch.ops.aten.select.int(stack_2, 1, 1)
    select_81 = torch.ops.aten.select.int(select_80, 1, 8);  select_80 = None
    sub_21 = torch.ops.aten.sub.Tensor(select_79, select_81);  select_79 = select_81 = None
    stack_8 = torch.ops.aten.stack.default([amax_18, div_57, div_58, div_59, sum_64, sum_65, select_66, select_67, select_68, select_69, sub_19, sub_20, sub_21], 1);  amax_18 = div_57 = div_58 = div_59 = sum_64 = sum_65 = select_66 = select_67 = select_68 = select_69 = sub_19 = sub_20 = sub_21 = None
    _softmax_5 = torch.ops.aten._softmax.default(add_64, 1, False)
    cat_43 = torch.ops.aten.cat.default([_softmax_5, stack_8], 1);  _softmax_5 = stack_8 = None
    gt_26 = torch.ops.aten.gt.Scalar(sum_58, 3);  sum_58 = None
    zeros_like_3 = torch.ops.aten.zeros_like.default(transpose_14, pin_memory = False)
    stack_9 = torch.ops.aten.stack.default([transpose_14, zeros_like_3], 1);  transpose_14 = zeros_like_3 = None
    unsqueeze_109 = torch.ops.aten.unsqueeze.default(stack_9, -1);  stack_9 = None
    flip = torch.ops.aten.flip.default(stack_3, [1])
    slice_76 = torch.ops.aten.slice.Tensor(flip, 4, 2, 3);  flip = None
    cat_44 = torch.ops.aten.cat.default([stack_3, unsqueeze_109, slice_76], -1);  unsqueeze_109 = slice_76 = None
    view_100 = torch.ops.aten.view.default(cat_44, [1, 2, 5, 60]);  cat_44 = None
    _tensor_constant20 = self._tensor_constant20
    expand_36 = torch.ops.aten.expand.default(_tensor_constant20, [1, 2, 5, 5]);  _tensor_constant20 = None
    cat_45 = torch.ops.aten.cat.default([view_100, expand_36], 3);  view_100 = expand_36 = None
    transpose_15 = torch.ops.aten.transpose.int(stack_3, 2, 3)
    clone_2 = torch.ops.aten.clone.default(transpose_15, memory_format = torch.contiguous_format);  transpose_15 = None
    _unsafe_view_2 = torch.ops.aten._unsafe_view.default(clone_2, [1, 2, 5, 50]);  clone_2 = None
    unsqueeze_110 = torch.ops.aten.unsqueeze.default(stack_7, 1);  stack_7 = None
    expand_37 = torch.ops.aten.expand.default(unsqueeze_110, [1, 2, 5, 6]);  unsqueeze_110 = None
    cat_46 = torch.ops.aten.cat.default([_unsafe_view_2, expand_37], 3);  _unsafe_view_2 = expand_37 = None
    view_101 = torch.ops.aten.view.default(cat_45, [10, 65]);  cat_45 = None
    _param_constant167 = self._param_constant167
    t_73 = torch.ops.aten.t.default(_param_constant167);  _param_constant167 = None
    _param_constant168 = self._param_constant168
    addmm_72 = torch.ops.aten.addmm.default(_param_constant168, view_101, t_73);  _param_constant168 = view_101 = t_73 = None
    view_102 = torch.ops.aten.view.default(addmm_72, [1, 2, 5, 48]);  addmm_72 = None
    silu_39 = torch.ops.aten.silu.default(view_102);  view_102 = None
    view_103 = torch.ops.aten.view.default(silu_39, [10, 48]);  silu_39 = None
    _param_constant169 = self._param_constant169
    t_74 = torch.ops.aten.t.default(_param_constant169);  _param_constant169 = None
    _param_constant170 = self._param_constant170
    addmm_73 = torch.ops.aten.addmm.default(_param_constant170, view_103, t_74);  _param_constant170 = view_103 = t_74 = None
    view_104 = torch.ops.aten.view.default(addmm_73, [1, 2, 5, 20]);  addmm_73 = None
    silu_40 = torch.ops.aten.silu.default(view_104);  view_104 = None
    view_105 = torch.ops.aten.view.default(silu_40, [1, 2, 100]);  silu_40 = None
    view_106 = torch.ops.aten.view.default(cat_46, [10, 56]);  cat_46 = None
    _param_constant171 = self._param_constant171
    t_75 = torch.ops.aten.t.default(_param_constant171);  _param_constant171 = None
    _param_constant172 = self._param_constant172
    addmm_74 = torch.ops.aten.addmm.default(_param_constant172, view_106, t_75);  _param_constant172 = view_106 = t_75 = None
    view_107 = torch.ops.aten.view.default(addmm_74, [1, 2, 5, 40]);  addmm_74 = None
    silu_41 = torch.ops.aten.silu.default(view_107);  view_107 = None
    view_108 = torch.ops.aten.view.default(silu_41, [10, 40]);  silu_41 = None
    _param_constant173 = self._param_constant173
    t_76 = torch.ops.aten.t.default(_param_constant173);  _param_constant173 = None
    _param_constant174 = self._param_constant174
    addmm_75 = torch.ops.aten.addmm.default(_param_constant174, view_108, t_76);  _param_constant174 = view_108 = t_76 = None
    view_109 = torch.ops.aten.view.default(addmm_75, [1, 2, 5, 16]);  addmm_75 = None
    silu_42 = torch.ops.aten.silu.default(view_109);  view_109 = None
    view_110 = torch.ops.aten.view.default(silu_42, [1, 2, 80]);  silu_42 = None
    cat_47 = torch.ops.aten.cat.default([stack_2, view_105, view_110], 2);  view_105 = view_110 = None
    view_111 = torch.ops.aten.view.default(cat_47, [2, 192]);  cat_47 = None
    _param_constant175 = self._param_constant175
    t_77 = torch.ops.aten.t.default(_param_constant175);  _param_constant175 = None
    _param_constant176 = self._param_constant176
    addmm_76 = torch.ops.aten.addmm.default(_param_constant176, view_111, t_77);  _param_constant176 = view_111 = t_77 = None
    view_112 = torch.ops.aten.view.default(addmm_76, [1, 2, 96]);  addmm_76 = None
    silu_43 = torch.ops.aten.silu.default(view_112);  view_112 = None
    view_113 = torch.ops.aten.view.default(silu_43, [2, 96]);  silu_43 = None
    _param_constant177 = self._param_constant177
    t_78 = torch.ops.aten.t.default(_param_constant177);  _param_constant177 = None
    _param_constant178 = self._param_constant178
    addmm_77 = torch.ops.aten.addmm.default(_param_constant178, view_113, t_78);  _param_constant178 = view_113 = t_78 = None
    view_114 = torch.ops.aten.view.default(addmm_77, [1, 2, 48]);  addmm_77 = None
    silu_44 = torch.ops.aten.silu.default(view_114);  view_114 = None
    clone_3 = torch.ops.aten.clone.default(getitem_42)
    _param_constant179 = self._param_constant179
    t_79 = torch.ops.aten.t.default(_param_constant179);  _param_constant179 = None
    _param_constant180 = self._param_constant180
    addmm_78 = torch.ops.aten.addmm.default(_param_constant180, clone_3, t_79);  _param_constant180 = clone_3 = t_79 = None
    silu_45 = torch.ops.aten.silu.default(addmm_78);  addmm_78 = None
    view_115 = torch.ops.aten.view.default(silu_44, [1, 96])
    select_82 = torch.ops.aten.select.int(silu_44, 1, 0)
    select_83 = torch.ops.aten.select.int(silu_44, 1, 1);  silu_44 = None
    sub_22 = torch.ops.aten.sub.Tensor(select_82, select_83);  select_82 = select_83 = None
    view_116 = torch.ops.aten.view.default(stack_2, [1, 24])
    cat_48 = torch.ops.aten.cat.default([silu_45, view_115, sub_22, view_116, cat_43], 1);  silu_45 = view_115 = sub_22 = view_116 = cat_43 = None
    _param_constant181 = self._param_constant181
    t_80 = torch.ops.aten.t.default(_param_constant181);  _param_constant181 = None
    _param_constant182 = self._param_constant182
    addmm_79 = torch.ops.aten.addmm.default(_param_constant182, cat_48, t_80);  _param_constant182 = cat_48 = t_80 = None
    silu_46 = torch.ops.aten.silu.default(addmm_79);  addmm_79 = None
    clone_4 = torch.ops.aten.clone.default(silu_46);  silu_46 = None
    _param_constant183 = self._param_constant183
    t_81 = torch.ops.aten.t.default(_param_constant183);  _param_constant183 = None
    _param_constant184 = self._param_constant184
    addmm_80 = torch.ops.aten.addmm.default(_param_constant184, clone_4, t_81);  _param_constant184 = clone_4 = t_81 = None
    silu_47 = torch.ops.aten.silu.default(addmm_80);  addmm_80 = None
    _param_constant185 = self._param_constant185
    t_82 = torch.ops.aten.t.default(_param_constant185);  _param_constant185 = None
    _param_constant186 = self._param_constant186
    addmm_81 = torch.ops.aten.addmm.default(_param_constant186, silu_47, t_82);  _param_constant186 = silu_47 = t_82 = None
    div_60 = torch.ops.aten.div.Tensor(addmm_81, 1.5);  addmm_81 = None
    tanh_3 = torch.ops.aten.tanh.default(div_60);  div_60 = None
    mul_110 = torch.ops.aten.mul.Tensor(tanh_3, 1.5);  tanh_3 = None
    _tensor_constant21 = self._tensor_constant21
    mul_111 = torch.ops.aten.mul.Tensor(mul_110, _tensor_constant21);  mul_110 = _tensor_constant21 = None
    unsqueeze_111 = torch.ops.aten.unsqueeze.default(gt_26, 1);  gt_26 = None
    mul_112 = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_111);  mul_111 = unsqueeze_111 = None
    mul_113 = torch.ops.aten.mul.Tensor(mul_112, 0.375);  mul_112 = None
    add_65 = torch.ops.aten.add.Tensor(add_64, mul_113);  add_64 = mul_113 = None
    _param_constant187 = self._param_constant187
    t_83 = torch.ops.aten.t.default(_param_constant187);  _param_constant187 = None
    _param_constant188 = self._param_constant188
    addmm_82 = torch.ops.aten.addmm.default(_param_constant188, cat_39, t_83);  _param_constant188 = cat_39 = t_83 = None
    silu_48 = torch.ops.aten.silu.default(addmm_82);  addmm_82 = None
    _param_constant189 = self._param_constant189
    t_84 = torch.ops.aten.t.default(_param_constant189);  _param_constant189 = None
    _param_constant190 = self._param_constant190
    addmm_83 = torch.ops.aten.addmm.default(_param_constant190, silu_48, t_84);  _param_constant190 = silu_48 = t_84 = None
    silu_49 = torch.ops.aten.silu.default(addmm_83);  addmm_83 = None
    mul_114 = torch.ops.aten.mul.Tensor(tanh_1, gather_12);  tanh_1 = None
    cat_49 = torch.ops.aten.cat.default([cat_38, mul_114], -1);  cat_38 = mul_114 = None
    view_117 = torch.ops.aten.view.default(cat_49, [3, 171]);  cat_49 = None
    _param_constant191 = self._param_constant191
    t_85 = torch.ops.aten.t.default(_param_constant191);  _param_constant191 = None
    _param_constant192 = self._param_constant192
    addmm_84 = torch.ops.aten.addmm.default(_param_constant192, view_117, t_85);  _param_constant192 = view_117 = t_85 = None
    view_118 = torch.ops.aten.view.default(addmm_84, [1, 3, 96]);  addmm_84 = None
    silu_50 = torch.ops.aten.silu.default(view_118);  view_118 = None
    view_119 = torch.ops.aten.view.default(silu_50, [3, 96]);  silu_50 = None
    _param_constant193 = self._param_constant193
    t_86 = torch.ops.aten.t.default(_param_constant193);  _param_constant193 = None
    _param_constant194 = self._param_constant194
    addmm_85 = torch.ops.aten.addmm.default(_param_constant194, view_119, t_86);  _param_constant194 = view_119 = t_86 = None
    view_120 = torch.ops.aten.view.default(addmm_85, [1, 3, 64]);  addmm_85 = None
    silu_51 = torch.ops.aten.silu.default(view_120);  view_120 = None
    any_14 = torch.ops.aten.any.dim(gather_12, -1, True)
    mul_115 = torch.ops.aten.mul.Tensor(silu_51, any_14);  silu_51 = any_14 = None
    sum_66 = torch.ops.aten.sum.dim_IntList(mul_94, [-1], True)
    mul_116 = torch.ops.aten.mul.Tensor(mul_115, sum_66);  sum_66 = None
    sum_67 = torch.ops.aten.sum.dim_IntList(mul_116, [1]);  mul_116 = None
    sum_68 = torch.ops.aten.sum.dim_IntList(mul_115, [1])
    cat_50 = torch.ops.aten.cat.default([silu_49, sum_67, sum_68], 1);  silu_49 = sum_67 = sum_68 = None
    unsqueeze_112 = torch.ops.aten.unsqueeze.default(cat_50, 1);  cat_50 = None
    expand_38 = torch.ops.aten.expand.default(unsqueeze_112, [-1, 3, -1]);  unsqueeze_112 = None
    cat_51 = torch.ops.aten.cat.default([mul_115, expand_38], -1);  mul_115 = expand_38 = None
    view_121 = torch.ops.aten.view.default(cat_51, [3, 240]);  cat_51 = None
    _param_constant195 = self._param_constant195
    t_87 = torch.ops.aten.t.default(_param_constant195);  _param_constant195 = None
    _param_constant196 = self._param_constant196
    addmm_86 = torch.ops.aten.addmm.default(_param_constant196, view_121, t_87);  _param_constant196 = view_121 = t_87 = None
    view_122 = torch.ops.aten.view.default(addmm_86, [1, 3, 96]);  addmm_86 = None
    silu_52 = torch.ops.aten.silu.default(view_122);  view_122 = None
    view_123 = torch.ops.aten.view.default(silu_52, [3, 96]);  silu_52 = None
    _param_constant197 = self._param_constant197
    t_88 = torch.ops.aten.t.default(_param_constant197);  _param_constant197 = None
    _param_constant198 = self._param_constant198
    addmm_87 = torch.ops.aten.addmm.default(_param_constant198, view_123, t_88);  _param_constant198 = view_123 = t_88 = None
    view_124 = torch.ops.aten.view.default(addmm_87, [1, 3, 6]);  addmm_87 = None
    div_61 = torch.ops.aten.div.Tensor(view_124, 3.0);  view_124 = None
    tanh_4 = torch.ops.aten.tanh.default(div_61);  div_61 = None
    mul_117 = torch.ops.aten.mul.Tensor(tanh_4, 3);  tanh_4 = None
    mul_118 = torch.ops.aten.mul.Tensor(mul_94, mul_117);  mul_94 = None
    sum_69 = torch.ops.aten.sum.dim_IntList(mul_118, [1, 2], True);  mul_118 = None
    sub_23 = torch.ops.aten.sub.Tensor(mul_117, sum_69);  mul_117 = sum_69 = None
    mul_119 = torch.ops.aten.mul.Tensor(sub_23, gather_12);  sub_23 = gather_12 = None
    unsqueeze_113 = torch.ops.aten.unsqueeze.default(bitwise_and_18, 1);  bitwise_and_18 = None
    mul_120 = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_113);  mul_119 = unsqueeze_113 = None
    zeros_like_4 = torch.ops.aten.zeros_like.default(add_61, pin_memory = False)
    view_125 = torch.ops.aten.view.default(zeros_like_4, [-1, 30, 6]);  zeros_like_4 = None
    unsqueeze_114 = torch.ops.aten.unsqueeze.default(getitem_49, 2);  getitem_49 = None
    expand_39 = torch.ops.aten.expand.default(unsqueeze_114, [-1, -1, 6]);  unsqueeze_114 = None
    scatter = torch.ops.aten.scatter.src(view_125, 1, expand_39, mul_120);  view_125 = expand_39 = mul_120 = None
    view_126 = torch.ops.aten.view.default(scatter, [1, 180]);  scatter = None
    add_66 = torch.ops.aten.add.Tensor(add_61, view_126);  add_61 = view_126 = None
    view_127 = torch.ops.aten.view.default(view_72, [1, 30, 6])
    any_15 = torch.ops.aten.any.dim(view_127, 2)
    sum_70 = torch.ops.aten.sum.dim_IntList(any_15, [1], True);  any_15 = None
    slice_77 = torch.ops.aten.slice.Tensor(x_1, 1, 167, 168)
    gt_27 = torch.ops.aten.gt.Scalar(slice_77, 0.5);  slice_77 = None
    ge_8 = torch.ops.aten.ge.Scalar(sum_70, 4)
    bitwise_and_19 = torch.ops.aten.bitwise_and.Tensor(gt_27, ge_8);  gt_27 = ge_8 = None
    bitwise_not_23 = torch.ops.aten.bitwise_not.default(view_72)
    masked_fill_13 = torch.ops.aten.masked_fill.Scalar(add_66, bitwise_not_23, -1000000000.0);  bitwise_not_23 = None
    _log_softmax_2 = torch.ops.aten._log_softmax.default(masked_fill_13, 1, False);  masked_fill_13 = None
    exp_3 = torch.ops.aten.exp.default(_log_softmax_2)
    mul_121 = torch.ops.aten.mul.Tensor(exp_3, view_72);  exp_3 = None
    permute_1 = torch.ops.aten.permute.default(stack_3, [0, 3, 1, 2, 4]);  stack_3 = None
    clone_5 = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
    _unsafe_view_3 = torch.ops.aten._unsafe_view.default(clone_5, [1, 5, 100]);  clone_5 = None
    unsqueeze_115 = torch.ops.aten.unsqueeze.default(_unsafe_view_3, 1);  _unsafe_view_3 = None
    expand_40 = torch.ops.aten.expand.default(unsqueeze_115, [-1, 6, -1, -1]);  unsqueeze_115 = None
    clone_6 = torch.ops.aten.clone.default(expand_40, memory_format = torch.contiguous_format);  expand_40 = None
    _unsafe_view_4 = torch.ops.aten._unsafe_view.default(clone_6, [1, 30, 100]);  clone_6 = None
    view_128 = torch.ops.aten.view.default(cat_26, [1, 30, 47]);  cat_26 = None
    _to_copy_43 = torch.ops.aten._to_copy.default(view_127, dtype = torch.float32);  view_127 = None
    view_129 = torch.ops.aten.view.default(mul_121, [1, 30, 6])
    clamp_7 = torch.ops.aten.clamp.default(_log_softmax_2, -10.0, 0.0)
    view_130 = torch.ops.aten.view.default(clamp_7, [1, 30, 6]);  clamp_7 = None
    div_62 = torch.ops.aten.div.Tensor(view_130, 5.0);  view_130 = None
    cat_52 = torch.ops.aten.cat.default([view_128, _unsafe_view_4, _to_copy_43, view_129, div_62], 2);  view_128 = _unsafe_view_4 = _to_copy_43 = view_129 = div_62 = None
    view_131 = torch.ops.aten.view.default(stack_2, [1, 24]);  stack_2 = None
    _softmax_6 = torch.ops.aten._softmax.default(add_65, 1, False);  add_65 = None
    _to_copy_44 = torch.ops.aten._to_copy.default(sum_70, dtype = torch.float32);  sum_70 = None
    div_63 = torch.ops.aten.div.Tensor(_to_copy_44, 20.0);  _to_copy_44 = None
    amax_19 = torch.ops.aten.amax.default(mul_121, [1], True)
    mul_122 = torch.ops.aten.mul.Tensor(mul_121, _log_softmax_2);  mul_121 = _log_softmax_2 = None
    sum_71 = torch.ops.aten.sum.dim_IntList(mul_122, [1], True);  mul_122 = None
    neg_11 = torch.ops.aten.neg.default(sum_71);  sum_71 = None
    div_64 = torch.ops.aten.div.Tensor(neg_11, 3);  neg_11 = None
    cat_53 = torch.ops.aten.cat.default([getitem_42, view_131, _softmax_6, div_63, amax_19, div_64], 1);  getitem_42 = view_131 = _softmax_6 = div_63 = amax_19 = div_64 = None
    bitwise_not_24 = torch.ops.aten.bitwise_not.default(view_72)
    masked_fill_14 = torch.ops.aten.masked_fill.Scalar(add_66, bitwise_not_24, -1000000000.0);  add_66 = bitwise_not_24 = None
    _softmax_7 = torch.ops.aten._softmax.default(masked_fill_14, 1, False)
    _param_constant199 = self._param_constant199
    t_89 = torch.ops.aten.t.default(_param_constant199);  _param_constant199 = None
    _param_constant200 = self._param_constant200
    addmm_88 = torch.ops.aten.addmm.default(_param_constant200, cat_53, t_89);  _param_constant200 = t_89 = None
    silu_53 = torch.ops.aten.silu.default(addmm_88);  addmm_88 = None
    view_132 = torch.ops.aten.view.default(cat_52, [30, 165])
    _param_constant201 = self._param_constant201
    t_90 = torch.ops.aten.t.default(_param_constant201);  _param_constant201 = None
    _param_constant202 = self._param_constant202
    addmm_89 = torch.ops.aten.addmm.default(_param_constant202, view_132, t_90);  _param_constant202 = view_132 = t_90 = None
    view_133 = torch.ops.aten.view.default(addmm_89, [1, 30, 80]);  addmm_89 = None
    silu_54 = torch.ops.aten.silu.default(view_133);  view_133 = None
    view_134 = torch.ops.aten.view.default(silu_54, [30, 80]);  silu_54 = None
    _param_constant203 = self._param_constant203
    t_91 = torch.ops.aten.t.default(_param_constant203);  _param_constant203 = None
    _param_constant204 = self._param_constant204
    addmm_90 = torch.ops.aten.addmm.default(_param_constant204, view_134, t_91);  _param_constant204 = view_134 = t_91 = None
    view_135 = torch.ops.aten.view.default(addmm_90, [1, 30, 48]);  addmm_90 = None
    silu_55 = torch.ops.aten.silu.default(view_135);  view_135 = None
    slice_78 = torch.ops.aten.slice.Tensor(cat_52, 2, -12, -6)
    sum_72 = torch.ops.aten.sum.dim_IntList(slice_78, [2], True);  slice_78 = None
    mul_123 = torch.ops.aten.mul.Tensor(silu_55, sum_72);  sum_72 = None
    sum_73 = torch.ops.aten.sum.dim_IntList(mul_123, [1]);  mul_123 = None
    cat_54 = torch.ops.aten.cat.default([silu_53, sum_73], 1);  silu_53 = sum_73 = None
    unsqueeze_116 = torch.ops.aten.unsqueeze.default(cat_54, 1);  cat_54 = None
    expand_41 = torch.ops.aten.expand.default(unsqueeze_116, [-1, 30, -1]);  unsqueeze_116 = None
    cat_55 = torch.ops.aten.cat.default([silu_55, expand_41], 2);  silu_55 = expand_41 = None
    view_136 = torch.ops.aten.view.default(cat_55, [30, 144]);  cat_55 = None
    _param_constant205 = self._param_constant205
    t_92 = torch.ops.aten.t.default(_param_constant205);  _param_constant205 = None
    _param_constant206 = self._param_constant206
    addmm_91 = torch.ops.aten.addmm.default(_param_constant206, view_136, t_92);  _param_constant206 = view_136 = t_92 = None
    view_137 = torch.ops.aten.view.default(addmm_91, [1, 30, 64]);  addmm_91 = None
    silu_56 = torch.ops.aten.silu.default(view_137);  view_137 = None
    view_138 = torch.ops.aten.view.default(silu_56, [30, 64]);  silu_56 = None
    _param_constant207 = self._param_constant207
    t_93 = torch.ops.aten.t.default(_param_constant207);  _param_constant207 = None
    _param_constant208 = self._param_constant208
    addmm_92 = torch.ops.aten.addmm.default(_param_constant208, view_138, t_93);  _param_constant208 = view_138 = t_93 = None
    view_139 = torch.ops.aten.view.default(addmm_92, [1, 30, 7]);  addmm_92 = None
    slice_79 = torch.ops.aten.slice.Tensor(cat_52, 2, -18, -12)
    slice_80 = torch.ops.aten.slice.Tensor(view_139, 2, 1, 9223372036854775807)
    mul_124 = torch.ops.aten.mul.Tensor(slice_80, slice_79)
    sum_74 = torch.ops.aten.sum.dim_IntList(mul_124, [2], True);  mul_124 = None
    sum_75 = torch.ops.aten.sum.dim_IntList(slice_79, [2], True);  slice_79 = None
    clamp_8 = torch.ops.aten.clamp.default(sum_75, 1.0);  sum_75 = None
    div_65 = torch.ops.aten.div.Tensor(sum_74, clamp_8);  sum_74 = clamp_8 = None
    sub_24 = torch.ops.aten.sub.Tensor(slice_80, div_65);  slice_80 = div_65 = None
    slice_81 = torch.ops.aten.slice.Tensor(view_139, 2, 0, 1);  view_139 = None
    div_66 = torch.ops.aten.div.Tensor(slice_81, 2.5);  slice_81 = None
    tanh_5 = torch.ops.aten.tanh.default(div_66);  div_66 = None
    mul_125 = torch.ops.aten.mul.Tensor(tanh_5, 2.5);  tanh_5 = None
    div_67 = torch.ops.aten.div.Tensor(sub_24, 1.5);  sub_24 = None
    tanh_6 = torch.ops.aten.tanh.default(div_67);  div_67 = None
    mul_126 = torch.ops.aten.mul.Tensor(tanh_6, 1.5);  tanh_6 = None
    add_67 = torch.ops.aten.add.Tensor(mul_125, mul_126);  mul_125 = mul_126 = None
    view_140 = torch.ops.aten.view.default(add_67, [1, 180]);  add_67 = None
    mul_127 = torch.ops.aten.mul.Tensor(view_140, bitwise_and_19);  view_140 = bitwise_and_19 = None
    mul_128 = torch.ops.aten.mul.Tensor(mul_127, 0.5);  mul_127 = None
    add_68 = torch.ops.aten.add.Tensor(masked_fill_14, mul_128);  masked_fill_14 = mul_128 = None
    _softmax_8 = torch.ops.aten._softmax.default(add_68, 1, False);  add_68 = None
    zeros_like_5 = torch.ops.aten.zeros_like.default(_softmax_7, pin_memory = False)
    scatter_add_ = torch.ops.aten.scatter_add_.default(zeros_like_5, 1, rep_1, _softmax_7);  zeros_like_5 = _softmax_7 = None
    zeros_like_6 = torch.ops.aten.zeros_like.default(_softmax_8, pin_memory = False)
    scatter_add__1 = torch.ops.aten.scatter_add_.default(zeros_like_6, 1, rep_1, _softmax_8);  zeros_like_6 = _softmax_8 = None
    arange_2 = torch.ops.aten.arange.default(180, device = device(type='cpu'), pin_memory = False)
    eq_23 = torch.ops.aten.eq.Tensor(rep_1, arange_2);  arange_2 = None
    bitwise_and_20 = torch.ops.aten.bitwise_and.Tensor(view_72, eq_23);  view_72 = eq_23 = None
    select_84 = torch.ops.aten.select.int(cat_53, 1, 280)
    select_85 = torch.ops.aten.select.int(cat_53, 1, 282);  cat_53 = None
    sub_25 = torch.ops.aten.sub.Tensor(select_84, select_85);  select_84 = select_85 = None
    select_86 = torch.ops.aten.select.int(x_1, 1, 170)
    mul_129 = torch.ops.aten.mul.Tensor(select_86, 10.0);  select_86 = None
    round_13 = torch.ops.aten.round.default(mul_129);  mul_129 = None
    _to_copy_45 = torch.ops.aten._to_copy.default(seat_1, dtype = torch.float32);  seat_1 = None
    div_68 = torch.ops.aten.div.Tensor(round_13, 5)
    eq_24 = torch.ops.aten.eq.Scalar(round_13, 4)
    _to_copy_46 = torch.ops.aten._to_copy.default(eq_24, dtype = torch.float32);  eq_24 = None
    ge_9 = torch.ops.aten.ge.Scalar(round_13, 5);  round_13 = None
    _to_copy_47 = torch.ops.aten._to_copy.default(ge_9, dtype = torch.float32);  ge_9 = None
    abs_1 = torch.ops.aten.abs.default(sub_25)
    topk_1 = torch.ops.aten.topk.default(scatter_add_, 2, 1)
    getitem_50 = topk_1[0]
    getitem_51 = topk_1[1];  topk_1 = getitem_51 = None
    select_87 = torch.ops.aten.select.int(getitem_50, 1, 0)
    select_88 = torch.ops.aten.select.int(getitem_50, 1, 1);  getitem_50 = None
    sub_26 = torch.ops.aten.sub.Tensor(select_87, select_88);  select_87 = select_88 = None
    clamp_min_10 = torch.ops.aten.clamp_min.default(scatter_add_, 1e-20)
    log_2 = torch.ops.aten.log.default(clamp_min_10);  clamp_min_10 = None
    mul_130 = torch.ops.aten.mul.Tensor(scatter_add_, log_2);  log_2 = None
    sum_76 = torch.ops.aten.sum.dim_IntList(mul_130, [1]);  mul_130 = None
    neg_12 = torch.ops.aten.neg.default(sum_76);  sum_76 = None
    div_69 = torch.ops.aten.div.Tensor(neg_12, 4.0);  neg_12 = None
    topk_2 = torch.ops.aten.topk.default(scatter_add__1, 2, 1)
    getitem_52 = topk_2[0]
    getitem_53 = topk_2[1];  topk_2 = getitem_53 = None
    select_89 = torch.ops.aten.select.int(getitem_52, 1, 0)
    select_90 = torch.ops.aten.select.int(getitem_52, 1, 1);  getitem_52 = None
    sub_27 = torch.ops.aten.sub.Tensor(select_89, select_90);  select_89 = select_90 = None
    argmax = torch.ops.aten.argmax.default(scatter_add_, 1)
    argmax_1 = torch.ops.aten.argmax.default(scatter_add__1, 1)
    ne = torch.ops.aten.ne.Tensor(argmax, argmax_1);  argmax = argmax_1 = None
    _to_copy_48 = torch.ops.aten._to_copy.default(ne, dtype = torch.float32);  ne = None
    sum_77 = torch.ops.aten.sum.dim_IntList(bitwise_and_20, [1])
    div_70 = torch.ops.aten.div.Tensor(sum_77, 60.0);  sum_77 = None
    slice_82 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    gt_28 = torch.ops.aten.gt.Scalar(slice_82, 0);  slice_82 = None
    sum_78 = torch.ops.aten.sum.dim_IntList(gt_28, [1]);  gt_28 = None
    div_71 = torch.ops.aten.div.Tensor(sum_78, 20.0);  sum_78 = None
    slice_83 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    sum_79 = torch.ops.aten.sum.dim_IntList(slice_83, [1]);  slice_83 = None
    div_72 = torch.ops.aten.div.Tensor(sum_79, 5.0);  sum_79 = None
    stack_10 = torch.ops.aten.stack.default([_to_copy_45, div_68, _to_copy_46, _to_copy_47, sub_25, abs_1, sub_26, div_69, sub_27, _to_copy_48, div_70, div_71, div_72], 1);  _to_copy_45 = div_68 = _to_copy_46 = _to_copy_47 = sub_25 = abs_1 = sub_26 = div_69 = sub_27 = _to_copy_48 = div_70 = div_71 = div_72 = None
    slice_84 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    view_141 = torch.ops.aten.view.default(slice_84, [-1, 6, 5]);  slice_84 = None
    mul_131 = torch.ops.aten.mul.Tensor(view_141, 20);  view_141 = None
    round_14 = torch.ops.aten.round.default(mul_131);  mul_131 = None
    arange_3 = torch.ops.aten.arange.default(5, device = device(type='cpu'), pin_memory = False)
    arange_4 = torch.ops.aten.arange.default(5, device = device(type='cpu'), pin_memory = False)
    slice_85 = torch.ops.aten.slice.Tensor(x_1, 1, 92, 154)
    slice_86 = torch.ops.aten.slice.Tensor(slice_85, 1, 0, 25)
    view_142 = torch.ops.aten.view.default(slice_86, [-1, 5, 5]);  slice_86 = None
    unsqueeze_117 = torch.ops.aten.unsqueeze.default(arange_3, 1)
    unsqueeze_118 = torch.ops.aten.unsqueeze.default(arange_3, 1)
    add_69 = torch.ops.aten.add.Tensor(unsqueeze_118, arange_4);  unsqueeze_118 = arange_4 = None
    remainder_1 = torch.ops.aten.remainder.Scalar(add_69, 5);  add_69 = None
    index_14 = torch.ops.aten.index.Tensor(view_142, [None, unsqueeze_117, remainder_1]);  unsqueeze_117 = remainder_1 = None
    gt_29 = torch.ops.aten.gt.Scalar(index_14, 0);  index_14 = None
    slice_87 = torch.ops.aten.slice.Tensor(slice_85, 1, 25, 50)
    view_143 = torch.ops.aten.view.default(slice_87, [-1, 5, 5]);  slice_87 = None
    slice_88 = torch.ops.aten.slice.Tensor(slice_85, 1, 50, 55);  slice_85 = None
    rsub_3 = torch.ops.aten.rsub.Scalar(slice_88, 1);  slice_88 = None
    add_70 = torch.ops.aten.add.Tensor(arange_3, 1);  arange_3 = None
    mul_132 = torch.ops.aten.mul.Tensor(rsub_3, add_70);  rsub_3 = add_70 = None
    round_15 = torch.ops.aten.round.default(mul_132);  mul_132 = None
    bitwise_not_25 = torch.ops.aten.bitwise_not.default(gt_29);  gt_29 = None
    sum_80 = torch.ops.aten.sum.dim_IntList(view_143, [2], True)
    eq_25 = torch.ops.aten.eq.Scalar(sum_80, 0);  sum_80 = None
    gt_30 = torch.ops.aten.gt.Scalar(view_143, 0);  view_143 = None
    bitwise_or_4 = torch.ops.aten.bitwise_or.Tensor(eq_25, gt_30);  eq_25 = gt_30 = None
    bitwise_and_21 = torch.ops.aten.bitwise_and.Tensor(bitwise_not_25, bitwise_or_4);  bitwise_not_25 = bitwise_or_4 = None
    unsqueeze_119 = torch.ops.aten.unsqueeze.default(round_15, 2)
    gt_31 = torch.ops.aten.gt.Scalar(unsqueeze_119, 0);  unsqueeze_119 = None
    bitwise_and_22 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_21, gt_31);  bitwise_and_21 = gt_31 = None
    unsqueeze_120 = torch.ops.aten.unsqueeze.default(bitwise_and_22, 1)
    unsqueeze_121 = torch.ops.aten.unsqueeze.default(round_14, 2)
    unsqueeze_122 = torch.ops.aten.unsqueeze.default(round_15, 1)
    unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, 3);  unsqueeze_122 = None
    ge_10 = torch.ops.aten.ge.Tensor(unsqueeze_121, unsqueeze_123);  unsqueeze_121 = unsqueeze_123 = None
    bitwise_and_23 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_120, ge_10);  unsqueeze_120 = ge_10 = None
    unsqueeze_124 = torch.ops.aten.unsqueeze.default(round_14, 2)
    unsqueeze_125 = torch.ops.aten.unsqueeze.default(round_15, 1)
    unsqueeze_126 = torch.ops.aten.unsqueeze.default(unsqueeze_125, 3);  unsqueeze_125 = None
    eq_26 = torch.ops.aten.eq.Tensor(unsqueeze_124, unsqueeze_126);  unsqueeze_124 = unsqueeze_126 = None
    bitwise_and_24 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_23, eq_26);  eq_26 = None
    sum_81 = torch.ops.aten.sum.dim_IntList(view_142, [2])
    unsqueeze_127 = torch.ops.aten.unsqueeze.default(sum_81, 1);  sum_81 = None
    unsqueeze_128 = torch.ops.aten.unsqueeze.default(unsqueeze_127, 3);  unsqueeze_127 = None
    eq_27 = torch.ops.aten.eq.Scalar(unsqueeze_128, 4);  unsqueeze_128 = None
    bitwise_and_25 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_23, eq_27);  eq_27 = None
    _to_copy_49 = torch.ops.aten._to_copy.default(bitwise_and_23, dtype = torch.float32);  bitwise_and_23 = None
    sum_82 = torch.ops.aten.sum.dim_IntList(_to_copy_49, [2]);  _to_copy_49 = None
    div_73 = torch.ops.aten.div.Tensor(sum_82, 5);  sum_82 = None
    any_16 = torch.ops.aten.any.dim(bitwise_and_24, 2);  bitwise_and_24 = None
    _to_copy_50 = torch.ops.aten._to_copy.default(any_16, dtype = torch.float32);  any_16 = None
    any_17 = torch.ops.aten.any.dim(bitwise_and_25, 2);  bitwise_and_25 = None
    _to_copy_51 = torch.ops.aten._to_copy.default(any_17, dtype = torch.float32);  any_17 = None
    stack_11 = torch.ops.aten.stack.default([div_73, _to_copy_50, _to_copy_51], 3);  div_73 = _to_copy_50 = _to_copy_51 = None
    slice_89 = torch.ops.aten.slice.Tensor(round_14, 1, 0, 5)
    slice_90 = torch.ops.aten.slice.Tensor(round_14, 1, 5, 9223372036854775807)
    add_71 = torch.ops.aten.add.Tensor(slice_89, slice_90);  slice_89 = slice_90 = None
    unsqueeze_129 = torch.ops.aten.unsqueeze.default(bitwise_and_22, 1);  bitwise_and_22 = None
    unsqueeze_130 = torch.ops.aten.unsqueeze.default(add_71, 2)
    unsqueeze_131 = torch.ops.aten.unsqueeze.default(round_15, 1)
    unsqueeze_132 = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None
    ge_11 = torch.ops.aten.ge.Tensor(unsqueeze_130, unsqueeze_132);  unsqueeze_130 = unsqueeze_132 = None
    bitwise_and_26 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_129, ge_11);  unsqueeze_129 = ge_11 = None
    unsqueeze_133 = torch.ops.aten.unsqueeze.default(add_71, 2);  add_71 = None
    unsqueeze_134 = torch.ops.aten.unsqueeze.default(round_15, 1);  round_15 = None
    unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, 3);  unsqueeze_134 = None
    eq_28 = torch.ops.aten.eq.Tensor(unsqueeze_133, unsqueeze_135);  unsqueeze_133 = unsqueeze_135 = None
    bitwise_and_27 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_26, eq_28);  eq_28 = None
    sum_83 = torch.ops.aten.sum.dim_IntList(view_142, [2]);  view_142 = None
    unsqueeze_136 = torch.ops.aten.unsqueeze.default(sum_83, 1);  sum_83 = None
    unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, 3);  unsqueeze_136 = None
    eq_29 = torch.ops.aten.eq.Scalar(unsqueeze_137, 4);  unsqueeze_137 = None
    bitwise_and_28 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_26, eq_29);  eq_29 = None
    _to_copy_52 = torch.ops.aten._to_copy.default(bitwise_and_26, dtype = torch.float32);  bitwise_and_26 = None
    sum_84 = torch.ops.aten.sum.dim_IntList(_to_copy_52, [2]);  _to_copy_52 = None
    div_74 = torch.ops.aten.div.Tensor(sum_84, 5);  sum_84 = None
    any_18 = torch.ops.aten.any.dim(bitwise_and_27, 2);  bitwise_and_27 = None
    _to_copy_53 = torch.ops.aten._to_copy.default(any_18, dtype = torch.float32);  any_18 = None
    any_19 = torch.ops.aten.any.dim(bitwise_and_28, 2);  bitwise_and_28 = None
    _to_copy_54 = torch.ops.aten._to_copy.default(any_19, dtype = torch.float32);  any_19 = None
    stack_12 = torch.ops.aten.stack.default([div_74, _to_copy_53, _to_copy_54], 3);  div_74 = _to_copy_53 = _to_copy_54 = None
    sum_85 = torch.ops.aten.sum.dim_IntList(stack_12, [2], True)
    sub_28 = torch.ops.aten.sub.Tensor(sum_85, stack_12);  sum_85 = stack_12 = None
    slice_91 = torch.ops.aten.slice.Tensor(stack_11, 1, 5, 9223372036854775807)
    add_72 = torch.ops.aten.add.Tensor(sub_28, slice_91);  sub_28 = slice_91 = None
    div_75 = torch.ops.aten.div.Tensor(add_72, 5.0);  add_72 = None
    slice_92 = torch.ops.aten.slice.Tensor(stack_11, 1, 5, 9223372036854775807)
    sum_86 = torch.ops.aten.sum.dim_IntList(slice_92, [2], True);  slice_92 = None
    slice_93 = torch.ops.aten.slice.Tensor(stack_11, 1, 5, 9223372036854775807)
    sub_29 = torch.ops.aten.sub.Tensor(sum_86, slice_93);  sum_86 = slice_93 = None
    div_76 = torch.ops.aten.div.Tensor(sub_29, 5.0);  sub_29 = None
    cat_56 = torch.ops.aten.cat.default([div_75, div_76], 1);  div_75 = div_76 = None
    sum_87 = torch.ops.aten.sum.dim_IntList(round_14, [1], True)
    sub_30 = torch.ops.aten.sub.Tensor(sum_87, round_14);  sum_87 = None
    div_77 = torch.ops.aten.div.Tensor(sub_30, 20.0);  sub_30 = None
    arange_5 = torch.ops.aten.arange.default(6, device = device(type='cpu'), pin_memory = False)
    unsqueeze_138 = torch.ops.aten.unsqueeze.default(arange_5, 0);  arange_5 = None
    unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, 2);  unsqueeze_138 = None
    eq_30 = torch.ops.aten.eq.Scalar(unsqueeze_139, 5);  unsqueeze_139 = None
    select_91 = torch.ops.aten.select.int(x_1, 1, 164)
    unsqueeze_140 = torch.ops.aten.unsqueeze.default(select_91, 1);  select_91 = None
    unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, 2);  unsqueeze_140 = None
    mul_133 = torch.ops.aten.mul.Tensor(eq_30, unsqueeze_141);  eq_30 = unsqueeze_141 = None
    expand_42 = torch.ops.aten.expand.default(mul_133, [-1, -1, 5]);  mul_133 = None
    unsqueeze_142 = torch.ops.aten.unsqueeze.default(div_77, 3);  div_77 = None
    unsqueeze_143 = torch.ops.aten.unsqueeze.default(round_14, 3);  round_14 = None
    div_78 = torch.ops.aten.div.Tensor(unsqueeze_143, 10.0);  unsqueeze_143 = None
    unsqueeze_144 = torch.ops.aten.unsqueeze.default(expand_42, 3);  expand_42 = None
    cat_57 = torch.ops.aten.cat.default([stack_11, cat_56, unsqueeze_142, div_78, unsqueeze_144], 3);  stack_11 = cat_56 = unsqueeze_142 = div_78 = unsqueeze_144 = None
    slice_94 = torch.ops.aten.slice.Tensor(cat_52, 2, 0, 47);  cat_52 = None
    clamp_9 = torch.ops.aten.clamp.default(slice_94, -4, 4);  slice_94 = None
    view_144 = torch.ops.aten.view.default(cat_57, [1, 30, 9]);  cat_57 = None
    slice_95 = torch.ops.aten.slice.Tensor(x_1, 1, 80, 85)
    slice_96 = torch.ops.aten.slice.Tensor(x_1, 1, 90, 91)
    arange_6 = torch.ops.aten.arange.default(180, device = device(type='cpu'), pin_memory = False)
    floor_divide = torch.ops.aten.floor_divide.default(arange_6, 30)
    remainder_2 = torch.ops.aten.remainder.Scalar(arange_6, 30)
    floor_divide_1 = torch.ops.aten.floor_divide.default(remainder_2, 6);  remainder_2 = None
    remainder_3 = torch.ops.aten.remainder.Scalar(arange_6, 6)
    clamp_max = torch.ops.aten.clamp_max.default(remainder_3, 4);  remainder_3 = None
    slice_97 = torch.ops.aten.slice.Tensor(x_1, 1, 0, 30)
    view_145 = torch.ops.aten.view.default(slice_97, [-1, 6, 5]);  slice_97 = None
    mul_134 = torch.ops.aten.mul.Tensor(view_145, 20);  view_145 = None
    round_16 = torch.ops.aten.round.default(mul_134);  mul_134 = None
    slice_98 = torch.ops.aten.slice.Tensor(x_1, 1, 30, 92)
    arange_7 = torch.ops.aten.arange.default(5, device = device(type='cpu'), pin_memory = False)
    unsqueeze_145 = torch.ops.aten.unsqueeze.default(arange_7, 1)
    add_73 = torch.ops.aten.add.Tensor(unsqueeze_145, arange_7);  unsqueeze_145 = None
    remainder_4 = torch.ops.aten.remainder.Scalar(add_73, 5);  add_73 = None
    slice_99 = torch.ops.aten.slice.Tensor(slice_98, 1, 0, 25)
    view_146 = torch.ops.aten.view.default(slice_99, [-1, 5, 5]);  slice_99 = None
    unsqueeze_146 = torch.ops.aten.unsqueeze.default(arange_7, 1)
    index_15 = torch.ops.aten.index.Tensor(view_146, [None, unsqueeze_146, remainder_4]);  unsqueeze_146 = None
    gt_32 = torch.ops.aten.gt.Scalar(index_15, 0.5);  index_15 = None
    ones_like_3 = torch.ops.aten.ones_like.default(view_146, pin_memory = False)
    add_74 = torch.ops.aten.add.Tensor(arange_7, 1)
    ge_12 = torch.ops.aten.ge.Scalar(add_74, 0);  add_74 = None
    add_75 = torch.ops.aten.add.Tensor(arange_7, 1)
    lt = torch.ops.aten.lt.Scalar(add_75, 5);  add_75 = None
    bitwise_and_29 = torch.ops.aten.bitwise_and.Tensor(ge_12, lt);  ge_12 = lt = None
    _to_copy_55 = torch.ops.aten._to_copy.default(bitwise_and_29, dtype = torch.float32);  bitwise_and_29 = None
    roll = torch.ops.aten.roll.default(view_146, [-1], [2])
    mul_135 = torch.ops.aten.mul.Tensor(ones_like_3, roll);  ones_like_3 = roll = None
    mul_136 = torch.ops.aten.mul.Tensor(mul_135, _to_copy_55);  mul_135 = _to_copy_55 = None
    add_76 = torch.ops.aten.add.Tensor(mul_136, 0)
    add_77 = torch.ops.aten.add.Tensor(arange_7, 2)
    ge_13 = torch.ops.aten.ge.Scalar(add_77, 0);  add_77 = None
    add_78 = torch.ops.aten.add.Tensor(arange_7, 2)
    lt_1 = torch.ops.aten.lt.Scalar(add_78, 5);  add_78 = None
    bitwise_and_30 = torch.ops.aten.bitwise_and.Tensor(ge_13, lt_1);  ge_13 = lt_1 = None
    _to_copy_56 = torch.ops.aten._to_copy.default(bitwise_and_30, dtype = torch.float32);  bitwise_and_30 = None
    roll_1 = torch.ops.aten.roll.default(view_146, [-2], [2])
    mul_137 = torch.ops.aten.mul.Tensor(mul_136, roll_1);  mul_136 = roll_1 = None
    mul_138 = torch.ops.aten.mul.Tensor(mul_137, _to_copy_56);  mul_137 = _to_copy_56 = None
    add_79 = torch.ops.aten.add.Tensor(add_76, mul_138);  add_76 = None
    add_80 = torch.ops.aten.add.Tensor(arange_7, 3)
    ge_14 = torch.ops.aten.ge.Scalar(add_80, 0);  add_80 = None
    add_81 = torch.ops.aten.add.Tensor(arange_7, 3)
    lt_2 = torch.ops.aten.lt.Scalar(add_81, 5);  add_81 = None
    bitwise_and_31 = torch.ops.aten.bitwise_and.Tensor(ge_14, lt_2);  ge_14 = lt_2 = None
    _to_copy_57 = torch.ops.aten._to_copy.default(bitwise_and_31, dtype = torch.float32);  bitwise_and_31 = None
    roll_2 = torch.ops.aten.roll.default(view_146, [-3], [2])
    mul_139 = torch.ops.aten.mul.Tensor(mul_138, roll_2);  mul_138 = roll_2 = None
    mul_140 = torch.ops.aten.mul.Tensor(mul_139, _to_copy_57);  mul_139 = _to_copy_57 = None
    add_82 = torch.ops.aten.add.Tensor(add_79, mul_140);  add_79 = None
    add_83 = torch.ops.aten.add.Tensor(arange_7, 4)
    ge_15 = torch.ops.aten.ge.Scalar(add_83, 0);  add_83 = None
    add_84 = torch.ops.aten.add.Tensor(arange_7, 4)
    lt_3 = torch.ops.aten.lt.Scalar(add_84, 5);  add_84 = None
    bitwise_and_32 = torch.ops.aten.bitwise_and.Tensor(ge_15, lt_3);  ge_15 = lt_3 = None
    _to_copy_58 = torch.ops.aten._to_copy.default(bitwise_and_32, dtype = torch.float32);  bitwise_and_32 = None
    roll_3 = torch.ops.aten.roll.default(view_146, [-4], [2])
    mul_141 = torch.ops.aten.mul.Tensor(mul_140, roll_3);  mul_140 = roll_3 = None
    mul_142 = torch.ops.aten.mul.Tensor(mul_141, _to_copy_58);  mul_141 = _to_copy_58 = None
    add_85 = torch.ops.aten.add.Tensor(add_82, mul_142);  add_82 = mul_142 = None
    ones_like_4 = torch.ops.aten.ones_like.default(view_146, pin_memory = False)
    add_86 = torch.ops.aten.add.Tensor(arange_7, -1)
    ge_16 = torch.ops.aten.ge.Scalar(add_86, 0);  add_86 = None
    add_87 = torch.ops.aten.add.Tensor(arange_7, -1)
    lt_4 = torch.ops.aten.lt.Scalar(add_87, 5);  add_87 = None
    bitwise_and_33 = torch.ops.aten.bitwise_and.Tensor(ge_16, lt_4);  ge_16 = lt_4 = None
    _to_copy_59 = torch.ops.aten._to_copy.default(bitwise_and_33, dtype = torch.float32);  bitwise_and_33 = None
    roll_4 = torch.ops.aten.roll.default(view_146, [1], [2])
    mul_143 = torch.ops.aten.mul.Tensor(ones_like_4, roll_4);  ones_like_4 = roll_4 = None
    mul_144 = torch.ops.aten.mul.Tensor(mul_143, _to_copy_59);  mul_143 = _to_copy_59 = None
    add_88 = torch.ops.aten.add.Tensor(add_85, mul_144);  add_85 = None
    add_89 = torch.ops.aten.add.Tensor(arange_7, -2)
    ge_17 = torch.ops.aten.ge.Scalar(add_89, 0);  add_89 = None
    add_90 = torch.ops.aten.add.Tensor(arange_7, -2)
    lt_5 = torch.ops.aten.lt.Scalar(add_90, 5);  add_90 = None
    bitwise_and_34 = torch.ops.aten.bitwise_and.Tensor(ge_17, lt_5);  ge_17 = lt_5 = None
    _to_copy_60 = torch.ops.aten._to_copy.default(bitwise_and_34, dtype = torch.float32);  bitwise_and_34 = None
    roll_5 = torch.ops.aten.roll.default(view_146, [2], [2])
    mul_145 = torch.ops.aten.mul.Tensor(mul_144, roll_5);  mul_144 = roll_5 = None
    mul_146 = torch.ops.aten.mul.Tensor(mul_145, _to_copy_60);  mul_145 = _to_copy_60 = None
    add_91 = torch.ops.aten.add.Tensor(add_88, mul_146);  add_88 = None
    add_92 = torch.ops.aten.add.Tensor(arange_7, -3)
    ge_18 = torch.ops.aten.ge.Scalar(add_92, 0);  add_92 = None
    add_93 = torch.ops.aten.add.Tensor(arange_7, -3)
    lt_6 = torch.ops.aten.lt.Scalar(add_93, 5);  add_93 = None
    bitwise_and_35 = torch.ops.aten.bitwise_and.Tensor(ge_18, lt_6);  ge_18 = lt_6 = None
    _to_copy_61 = torch.ops.aten._to_copy.default(bitwise_and_35, dtype = torch.float32);  bitwise_and_35 = None
    roll_6 = torch.ops.aten.roll.default(view_146, [3], [2])
    mul_147 = torch.ops.aten.mul.Tensor(mul_146, roll_6);  mul_146 = roll_6 = None
    mul_148 = torch.ops.aten.mul.Tensor(mul_147, _to_copy_61);  mul_147 = _to_copy_61 = None
    add_94 = torch.ops.aten.add.Tensor(add_91, mul_148);  add_91 = None
    add_95 = torch.ops.aten.add.Tensor(arange_7, -4)
    ge_19 = torch.ops.aten.ge.Scalar(add_95, 0);  add_95 = None
    add_96 = torch.ops.aten.add.Tensor(arange_7, -4)
    lt_7 = torch.ops.aten.lt.Scalar(add_96, 5);  add_96 = None
    bitwise_and_36 = torch.ops.aten.bitwise_and.Tensor(ge_19, lt_7);  ge_19 = lt_7 = None
    _to_copy_62 = torch.ops.aten._to_copy.default(bitwise_and_36, dtype = torch.float32);  bitwise_and_36 = None
    roll_7 = torch.ops.aten.roll.default(view_146, [4], [2])
    mul_149 = torch.ops.aten.mul.Tensor(mul_148, roll_7);  mul_148 = roll_7 = None
    mul_150 = torch.ops.aten.mul.Tensor(mul_149, _to_copy_62);  mul_149 = _to_copy_62 = None
    add_97 = torch.ops.aten.add.Tensor(add_94, mul_150);  add_94 = mul_150 = None
    gt_33 = torch.ops.aten.gt.Scalar(add_97, 0)
    _to_copy_63 = torch.ops.aten._to_copy.default(gt_33, dtype = torch.float32);  gt_33 = None
    add_98 = torch.ops.aten.add.Tensor(add_97, _to_copy_63);  add_97 = _to_copy_63 = None
    transpose_16 = torch.ops.aten.transpose.int(view_146, 1, 2)
    ones_like_5 = torch.ops.aten.ones_like.default(transpose_16, pin_memory = False)
    add_99 = torch.ops.aten.add.Tensor(arange_7, 1)
    ge_20 = torch.ops.aten.ge.Scalar(add_99, 0);  add_99 = None
    add_100 = torch.ops.aten.add.Tensor(arange_7, 1)
    lt_8 = torch.ops.aten.lt.Scalar(add_100, 5);  add_100 = None
    bitwise_and_37 = torch.ops.aten.bitwise_and.Tensor(ge_20, lt_8);  ge_20 = lt_8 = None
    _to_copy_64 = torch.ops.aten._to_copy.default(bitwise_and_37, dtype = torch.float32);  bitwise_and_37 = None
    roll_8 = torch.ops.aten.roll.default(transpose_16, [-1], [2])
    mul_151 = torch.ops.aten.mul.Tensor(ones_like_5, roll_8);  ones_like_5 = roll_8 = None
    mul_152 = torch.ops.aten.mul.Tensor(mul_151, _to_copy_64);  mul_151 = _to_copy_64 = None
    add_101 = torch.ops.aten.add.Tensor(mul_152, 0)
    add_102 = torch.ops.aten.add.Tensor(arange_7, 2)
    ge_21 = torch.ops.aten.ge.Scalar(add_102, 0);  add_102 = None
    add_103 = torch.ops.aten.add.Tensor(arange_7, 2)
    lt_9 = torch.ops.aten.lt.Scalar(add_103, 5);  add_103 = None
    bitwise_and_38 = torch.ops.aten.bitwise_and.Tensor(ge_21, lt_9);  ge_21 = lt_9 = None
    _to_copy_65 = torch.ops.aten._to_copy.default(bitwise_and_38, dtype = torch.float32);  bitwise_and_38 = None
    roll_9 = torch.ops.aten.roll.default(transpose_16, [-2], [2])
    mul_153 = torch.ops.aten.mul.Tensor(mul_152, roll_9);  mul_152 = roll_9 = None
    mul_154 = torch.ops.aten.mul.Tensor(mul_153, _to_copy_65);  mul_153 = _to_copy_65 = None
    add_104 = torch.ops.aten.add.Tensor(add_101, mul_154);  add_101 = None
    add_105 = torch.ops.aten.add.Tensor(arange_7, 3)
    ge_22 = torch.ops.aten.ge.Scalar(add_105, 0);  add_105 = None
    add_106 = torch.ops.aten.add.Tensor(arange_7, 3)
    lt_10 = torch.ops.aten.lt.Scalar(add_106, 5);  add_106 = None
    bitwise_and_39 = torch.ops.aten.bitwise_and.Tensor(ge_22, lt_10);  ge_22 = lt_10 = None
    _to_copy_66 = torch.ops.aten._to_copy.default(bitwise_and_39, dtype = torch.float32);  bitwise_and_39 = None
    roll_10 = torch.ops.aten.roll.default(transpose_16, [-3], [2])
    mul_155 = torch.ops.aten.mul.Tensor(mul_154, roll_10);  mul_154 = roll_10 = None
    mul_156 = torch.ops.aten.mul.Tensor(mul_155, _to_copy_66);  mul_155 = _to_copy_66 = None
    add_107 = torch.ops.aten.add.Tensor(add_104, mul_156);  add_104 = None
    add_108 = torch.ops.aten.add.Tensor(arange_7, 4)
    ge_23 = torch.ops.aten.ge.Scalar(add_108, 0);  add_108 = None
    add_109 = torch.ops.aten.add.Tensor(arange_7, 4)
    lt_11 = torch.ops.aten.lt.Scalar(add_109, 5);  add_109 = None
    bitwise_and_40 = torch.ops.aten.bitwise_and.Tensor(ge_23, lt_11);  ge_23 = lt_11 = None
    _to_copy_67 = torch.ops.aten._to_copy.default(bitwise_and_40, dtype = torch.float32);  bitwise_and_40 = None
    roll_11 = torch.ops.aten.roll.default(transpose_16, [-4], [2])
    mul_157 = torch.ops.aten.mul.Tensor(mul_156, roll_11);  mul_156 = roll_11 = None
    mul_158 = torch.ops.aten.mul.Tensor(mul_157, _to_copy_67);  mul_157 = _to_copy_67 = None
    add_110 = torch.ops.aten.add.Tensor(add_107, mul_158);  add_107 = mul_158 = None
    ones_like_6 = torch.ops.aten.ones_like.default(transpose_16, pin_memory = False)
    add_111 = torch.ops.aten.add.Tensor(arange_7, -1)
    ge_24 = torch.ops.aten.ge.Scalar(add_111, 0);  add_111 = None
    add_112 = torch.ops.aten.add.Tensor(arange_7, -1)
    lt_12 = torch.ops.aten.lt.Scalar(add_112, 5);  add_112 = None
    bitwise_and_41 = torch.ops.aten.bitwise_and.Tensor(ge_24, lt_12);  ge_24 = lt_12 = None
    _to_copy_68 = torch.ops.aten._to_copy.default(bitwise_and_41, dtype = torch.float32);  bitwise_and_41 = None
    roll_12 = torch.ops.aten.roll.default(transpose_16, [1], [2])
    mul_159 = torch.ops.aten.mul.Tensor(ones_like_6, roll_12);  ones_like_6 = roll_12 = None
    mul_160 = torch.ops.aten.mul.Tensor(mul_159, _to_copy_68);  mul_159 = _to_copy_68 = None
    add_113 = torch.ops.aten.add.Tensor(add_110, mul_160);  add_110 = None
    add_114 = torch.ops.aten.add.Tensor(arange_7, -2)
    ge_25 = torch.ops.aten.ge.Scalar(add_114, 0);  add_114 = None
    add_115 = torch.ops.aten.add.Tensor(arange_7, -2)
    lt_13 = torch.ops.aten.lt.Scalar(add_115, 5);  add_115 = None
    bitwise_and_42 = torch.ops.aten.bitwise_and.Tensor(ge_25, lt_13);  ge_25 = lt_13 = None
    _to_copy_69 = torch.ops.aten._to_copy.default(bitwise_and_42, dtype = torch.float32);  bitwise_and_42 = None
    roll_13 = torch.ops.aten.roll.default(transpose_16, [2], [2])
    mul_161 = torch.ops.aten.mul.Tensor(mul_160, roll_13);  mul_160 = roll_13 = None
    mul_162 = torch.ops.aten.mul.Tensor(mul_161, _to_copy_69);  mul_161 = _to_copy_69 = None
    add_116 = torch.ops.aten.add.Tensor(add_113, mul_162);  add_113 = None
    add_117 = torch.ops.aten.add.Tensor(arange_7, -3)
    ge_26 = torch.ops.aten.ge.Scalar(add_117, 0);  add_117 = None
    add_118 = torch.ops.aten.add.Tensor(arange_7, -3)
    lt_14 = torch.ops.aten.lt.Scalar(add_118, 5);  add_118 = None
    bitwise_and_43 = torch.ops.aten.bitwise_and.Tensor(ge_26, lt_14);  ge_26 = lt_14 = None
    _to_copy_70 = torch.ops.aten._to_copy.default(bitwise_and_43, dtype = torch.float32);  bitwise_and_43 = None
    roll_14 = torch.ops.aten.roll.default(transpose_16, [3], [2])
    mul_163 = torch.ops.aten.mul.Tensor(mul_162, roll_14);  mul_162 = roll_14 = None
    mul_164 = torch.ops.aten.mul.Tensor(mul_163, _to_copy_70);  mul_163 = _to_copy_70 = None
    add_119 = torch.ops.aten.add.Tensor(add_116, mul_164);  add_116 = None
    add_120 = torch.ops.aten.add.Tensor(arange_7, -4)
    ge_27 = torch.ops.aten.ge.Scalar(add_120, 0);  add_120 = None
    add_121 = torch.ops.aten.add.Tensor(arange_7, -4)
    lt_15 = torch.ops.aten.lt.Scalar(add_121, 5);  add_121 = None
    bitwise_and_44 = torch.ops.aten.bitwise_and.Tensor(ge_27, lt_15);  ge_27 = lt_15 = None
    _to_copy_71 = torch.ops.aten._to_copy.default(bitwise_and_44, dtype = torch.float32);  bitwise_and_44 = None
    roll_15 = torch.ops.aten.roll.default(transpose_16, [4], [2]);  transpose_16 = None
    mul_165 = torch.ops.aten.mul.Tensor(mul_164, roll_15);  mul_164 = roll_15 = None
    mul_166 = torch.ops.aten.mul.Tensor(mul_165, _to_copy_71);  mul_165 = _to_copy_71 = None
    add_122 = torch.ops.aten.add.Tensor(add_119, mul_166);  add_119 = mul_166 = None
    gt_34 = torch.ops.aten.gt.Scalar(add_122, 0)
    _to_copy_72 = torch.ops.aten._to_copy.default(gt_34, dtype = torch.float32);  gt_34 = None
    add_123 = torch.ops.aten.add.Tensor(add_122, _to_copy_72);  add_122 = _to_copy_72 = None
    transpose_17 = torch.ops.aten.transpose.int(add_123, 1, 2);  add_123 = None
    add_124 = torch.ops.aten.add.Tensor(add_98, transpose_17)
    clamp_min_11 = torch.ops.aten.clamp_min.default(add_124, 1);  add_124 = None
    unsqueeze_147 = torch.ops.aten.unsqueeze.default(arange_7, 1)
    index_16 = torch.ops.aten.index.Tensor(clamp_min_11, [None, unsqueeze_147, remainder_4]);  clamp_min_11 = unsqueeze_147 = None
    sum_88 = torch.ops.aten.sum.dim_IntList(view_146, [2])
    slice_100 = torch.ops.aten.slice.Tensor(slice_98, 1, 25, 50)
    view_147 = torch.ops.aten.view.default(slice_100, [-1, 5, 5]);  slice_100 = None
    slice_101 = torch.ops.aten.slice.Tensor(slice_98, 1, 50, 55);  slice_98 = None
    rsub_4 = torch.ops.aten.rsub.Scalar(slice_101, 1);  slice_101 = None
    add_125 = torch.ops.aten.add.Tensor(arange_7, 1)
    mul_167 = torch.ops.aten.mul.Tensor(rsub_4, add_125);  rsub_4 = add_125 = None
    round_17 = torch.ops.aten.round.default(mul_167);  mul_167 = None
    bitwise_not_26 = torch.ops.aten.bitwise_not.default(gt_32)
    sum_89 = torch.ops.aten.sum.dim_IntList(view_147, [2], True)
    eq_31 = torch.ops.aten.eq.Scalar(sum_89, 0);  sum_89 = None
    gt_35 = torch.ops.aten.gt.Scalar(view_147, 0);  view_147 = None
    bitwise_or_5 = torch.ops.aten.bitwise_or.Tensor(eq_31, gt_35);  eq_31 = gt_35 = None
    bitwise_and_45 = torch.ops.aten.bitwise_and.Tensor(bitwise_not_26, bitwise_or_5);  bitwise_not_26 = bitwise_or_5 = None
    unsqueeze_148 = torch.ops.aten.unsqueeze.default(round_17, 2)
    gt_36 = torch.ops.aten.gt.Scalar(unsqueeze_148, 0);  unsqueeze_148 = None
    bitwise_and_46 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_45, gt_36);  bitwise_and_45 = gt_36 = bitwise_and_46 = None
    unsqueeze_149 = torch.ops.aten.unsqueeze.default(sum_88, 2)
    eq_32 = torch.ops.aten.eq.Scalar(unsqueeze_149, 4);  unsqueeze_149 = None
    _to_copy_73 = torch.ops.aten._to_copy.default(eq_32, dtype = torch.float32);  eq_32 = None
    mul_168 = torch.ops.aten.mul.Tensor(_to_copy_73, 2);  _to_copy_73 = None
    sum_90 = torch.ops.aten.sum.dim_IntList(view_146, [1]);  view_146 = None
    index_17 = torch.ops.aten.index.Tensor(sum_90, [None, remainder_4]);  sum_90 = None
    eq_33 = torch.ops.aten.eq.Scalar(index_17, 4);  index_17 = None
    _to_copy_74 = torch.ops.aten._to_copy.default(eq_33, dtype = torch.float32);  eq_33 = None
    mul_169 = torch.ops.aten.mul.Tensor(_to_copy_74, 7);  _to_copy_74 = None
    add_126 = torch.ops.aten.add.Tensor(mul_168, mul_169);  mul_168 = mul_169 = None
    sum_91 = torch.ops.aten.sum.dim_IntList(gt_32, [1], True);  gt_32 = None
    eq_34 = torch.ops.aten.eq.Scalar(sum_91, 4);  sum_91 = None
    _to_copy_75 = torch.ops.aten._to_copy.default(eq_34, dtype = torch.float32);  eq_34 = None
    mul_170 = torch.ops.aten.mul.Tensor(_to_copy_75, 10);  _to_copy_75 = None
    add_127 = torch.ops.aten.add.Tensor(add_126, mul_170);  add_126 = mul_170 = None
    mul_171 = torch.ops.aten.mul.Tensor(add_98, transpose_17);  add_98 = transpose_17 = None
    gt_37 = torch.ops.aten.gt.Scalar(mul_171, 0);  mul_171 = None
    unsqueeze_150 = torch.ops.aten.unsqueeze.default(arange_7, 1);  arange_7 = None
    index_18 = torch.ops.aten.index.Tensor(gt_37, [None, unsqueeze_150, remainder_4]);  gt_37 = unsqueeze_150 = remainder_4 = None
    slice_102 = torch.ops.aten.slice.Tensor(x_1, 1, 92, 154)
    arange_8 = torch.ops.aten.arange.default(5, device = device(type='cpu'), pin_memory = False)
    unsqueeze_151 = torch.ops.aten.unsqueeze.default(arange_8, 1)
    add_128 = torch.ops.aten.add.Tensor(unsqueeze_151, arange_8);  unsqueeze_151 = None
    remainder_5 = torch.ops.aten.remainder.Scalar(add_128, 5);  add_128 = None
    slice_103 = torch.ops.aten.slice.Tensor(slice_102, 1, 0, 25)
    view_148 = torch.ops.aten.view.default(slice_103, [-1, 5, 5]);  slice_103 = None
    unsqueeze_152 = torch.ops.aten.unsqueeze.default(arange_8, 1)
    index_19 = torch.ops.aten.index.Tensor(view_148, [None, unsqueeze_152, remainder_5]);  unsqueeze_152 = None
    gt_38 = torch.ops.aten.gt.Scalar(index_19, 0.5);  index_19 = None
    ones_like_7 = torch.ops.aten.ones_like.default(view_148, pin_memory = False)
    add_129 = torch.ops.aten.add.Tensor(arange_8, 1)
    ge_28 = torch.ops.aten.ge.Scalar(add_129, 0);  add_129 = None
    add_130 = torch.ops.aten.add.Tensor(arange_8, 1)
    lt_16 = torch.ops.aten.lt.Scalar(add_130, 5);  add_130 = None
    bitwise_and_47 = torch.ops.aten.bitwise_and.Tensor(ge_28, lt_16);  ge_28 = lt_16 = None
    _to_copy_76 = torch.ops.aten._to_copy.default(bitwise_and_47, dtype = torch.float32);  bitwise_and_47 = None
    roll_16 = torch.ops.aten.roll.default(view_148, [-1], [2])
    mul_172 = torch.ops.aten.mul.Tensor(ones_like_7, roll_16);  ones_like_7 = roll_16 = None
    mul_173 = torch.ops.aten.mul.Tensor(mul_172, _to_copy_76);  mul_172 = _to_copy_76 = None
    add_131 = torch.ops.aten.add.Tensor(mul_173, 0)
    add_132 = torch.ops.aten.add.Tensor(arange_8, 2)
    ge_29 = torch.ops.aten.ge.Scalar(add_132, 0);  add_132 = None
    add_133 = torch.ops.aten.add.Tensor(arange_8, 2)
    lt_17 = torch.ops.aten.lt.Scalar(add_133, 5);  add_133 = None
    bitwise_and_48 = torch.ops.aten.bitwise_and.Tensor(ge_29, lt_17);  ge_29 = lt_17 = None
    _to_copy_77 = torch.ops.aten._to_copy.default(bitwise_and_48, dtype = torch.float32);  bitwise_and_48 = None
    roll_17 = torch.ops.aten.roll.default(view_148, [-2], [2])
    mul_174 = torch.ops.aten.mul.Tensor(mul_173, roll_17);  mul_173 = roll_17 = None
    mul_175 = torch.ops.aten.mul.Tensor(mul_174, _to_copy_77);  mul_174 = _to_copy_77 = None
    add_134 = torch.ops.aten.add.Tensor(add_131, mul_175);  add_131 = None
    add_135 = torch.ops.aten.add.Tensor(arange_8, 3)
    ge_30 = torch.ops.aten.ge.Scalar(add_135, 0);  add_135 = None
    add_136 = torch.ops.aten.add.Tensor(arange_8, 3)
    lt_18 = torch.ops.aten.lt.Scalar(add_136, 5);  add_136 = None
    bitwise_and_49 = torch.ops.aten.bitwise_and.Tensor(ge_30, lt_18);  ge_30 = lt_18 = None
    _to_copy_78 = torch.ops.aten._to_copy.default(bitwise_and_49, dtype = torch.float32);  bitwise_and_49 = None
    roll_18 = torch.ops.aten.roll.default(view_148, [-3], [2])
    mul_176 = torch.ops.aten.mul.Tensor(mul_175, roll_18);  mul_175 = roll_18 = None
    mul_177 = torch.ops.aten.mul.Tensor(mul_176, _to_copy_78);  mul_176 = _to_copy_78 = None
    add_137 = torch.ops.aten.add.Tensor(add_134, mul_177);  add_134 = None
    add_138 = torch.ops.aten.add.Tensor(arange_8, 4)
    ge_31 = torch.ops.aten.ge.Scalar(add_138, 0);  add_138 = None
    add_139 = torch.ops.aten.add.Tensor(arange_8, 4)
    lt_19 = torch.ops.aten.lt.Scalar(add_139, 5);  add_139 = None
    bitwise_and_50 = torch.ops.aten.bitwise_and.Tensor(ge_31, lt_19);  ge_31 = lt_19 = None
    _to_copy_79 = torch.ops.aten._to_copy.default(bitwise_and_50, dtype = torch.float32);  bitwise_and_50 = None
    roll_19 = torch.ops.aten.roll.default(view_148, [-4], [2])
    mul_178 = torch.ops.aten.mul.Tensor(mul_177, roll_19);  mul_177 = roll_19 = None
    mul_179 = torch.ops.aten.mul.Tensor(mul_178, _to_copy_79);  mul_178 = _to_copy_79 = None
    add_140 = torch.ops.aten.add.Tensor(add_137, mul_179);  add_137 = mul_179 = None
    ones_like_8 = torch.ops.aten.ones_like.default(view_148, pin_memory = False)
    add_141 = torch.ops.aten.add.Tensor(arange_8, -1)
    ge_32 = torch.ops.aten.ge.Scalar(add_141, 0);  add_141 = None
    add_142 = torch.ops.aten.add.Tensor(arange_8, -1)
    lt_20 = torch.ops.aten.lt.Scalar(add_142, 5);  add_142 = None
    bitwise_and_51 = torch.ops.aten.bitwise_and.Tensor(ge_32, lt_20);  ge_32 = lt_20 = None
    _to_copy_80 = torch.ops.aten._to_copy.default(bitwise_and_51, dtype = torch.float32);  bitwise_and_51 = None
    roll_20 = torch.ops.aten.roll.default(view_148, [1], [2])
    mul_180 = torch.ops.aten.mul.Tensor(ones_like_8, roll_20);  ones_like_8 = roll_20 = None
    mul_181 = torch.ops.aten.mul.Tensor(mul_180, _to_copy_80);  mul_180 = _to_copy_80 = None
    add_143 = torch.ops.aten.add.Tensor(add_140, mul_181);  add_140 = None
    add_144 = torch.ops.aten.add.Tensor(arange_8, -2)
    ge_33 = torch.ops.aten.ge.Scalar(add_144, 0);  add_144 = None
    add_145 = torch.ops.aten.add.Tensor(arange_8, -2)
    lt_21 = torch.ops.aten.lt.Scalar(add_145, 5);  add_145 = None
    bitwise_and_52 = torch.ops.aten.bitwise_and.Tensor(ge_33, lt_21);  ge_33 = lt_21 = None
    _to_copy_81 = torch.ops.aten._to_copy.default(bitwise_and_52, dtype = torch.float32);  bitwise_and_52 = None
    roll_21 = torch.ops.aten.roll.default(view_148, [2], [2])
    mul_182 = torch.ops.aten.mul.Tensor(mul_181, roll_21);  mul_181 = roll_21 = None
    mul_183 = torch.ops.aten.mul.Tensor(mul_182, _to_copy_81);  mul_182 = _to_copy_81 = None
    add_146 = torch.ops.aten.add.Tensor(add_143, mul_183);  add_143 = None
    add_147 = torch.ops.aten.add.Tensor(arange_8, -3)
    ge_34 = torch.ops.aten.ge.Scalar(add_147, 0);  add_147 = None
    add_148 = torch.ops.aten.add.Tensor(arange_8, -3)
    lt_22 = torch.ops.aten.lt.Scalar(add_148, 5);  add_148 = None
    bitwise_and_53 = torch.ops.aten.bitwise_and.Tensor(ge_34, lt_22);  ge_34 = lt_22 = None
    _to_copy_82 = torch.ops.aten._to_copy.default(bitwise_and_53, dtype = torch.float32);  bitwise_and_53 = None
    roll_22 = torch.ops.aten.roll.default(view_148, [3], [2])
    mul_184 = torch.ops.aten.mul.Tensor(mul_183, roll_22);  mul_183 = roll_22 = None
    mul_185 = torch.ops.aten.mul.Tensor(mul_184, _to_copy_82);  mul_184 = _to_copy_82 = None
    add_149 = torch.ops.aten.add.Tensor(add_146, mul_185);  add_146 = None
    add_150 = torch.ops.aten.add.Tensor(arange_8, -4)
    ge_35 = torch.ops.aten.ge.Scalar(add_150, 0);  add_150 = None
    add_151 = torch.ops.aten.add.Tensor(arange_8, -4)
    lt_23 = torch.ops.aten.lt.Scalar(add_151, 5);  add_151 = None
    bitwise_and_54 = torch.ops.aten.bitwise_and.Tensor(ge_35, lt_23);  ge_35 = lt_23 = None
    _to_copy_83 = torch.ops.aten._to_copy.default(bitwise_and_54, dtype = torch.float32);  bitwise_and_54 = None
    roll_23 = torch.ops.aten.roll.default(view_148, [4], [2])
    mul_186 = torch.ops.aten.mul.Tensor(mul_185, roll_23);  mul_185 = roll_23 = None
    mul_187 = torch.ops.aten.mul.Tensor(mul_186, _to_copy_83);  mul_186 = _to_copy_83 = None
    add_152 = torch.ops.aten.add.Tensor(add_149, mul_187);  add_149 = mul_187 = None
    gt_39 = torch.ops.aten.gt.Scalar(add_152, 0)
    _to_copy_84 = torch.ops.aten._to_copy.default(gt_39, dtype = torch.float32);  gt_39 = None
    add_153 = torch.ops.aten.add.Tensor(add_152, _to_copy_84);  add_152 = _to_copy_84 = None
    transpose_18 = torch.ops.aten.transpose.int(view_148, 1, 2)
    ones_like_9 = torch.ops.aten.ones_like.default(transpose_18, pin_memory = False)
    add_154 = torch.ops.aten.add.Tensor(arange_8, 1)
    ge_36 = torch.ops.aten.ge.Scalar(add_154, 0);  add_154 = None
    add_155 = torch.ops.aten.add.Tensor(arange_8, 1)
    lt_24 = torch.ops.aten.lt.Scalar(add_155, 5);  add_155 = None
    bitwise_and_55 = torch.ops.aten.bitwise_and.Tensor(ge_36, lt_24);  ge_36 = lt_24 = None
    _to_copy_85 = torch.ops.aten._to_copy.default(bitwise_and_55, dtype = torch.float32);  bitwise_and_55 = None
    roll_24 = torch.ops.aten.roll.default(transpose_18, [-1], [2])
    mul_188 = torch.ops.aten.mul.Tensor(ones_like_9, roll_24);  ones_like_9 = roll_24 = None
    mul_189 = torch.ops.aten.mul.Tensor(mul_188, _to_copy_85);  mul_188 = _to_copy_85 = None
    add_156 = torch.ops.aten.add.Tensor(mul_189, 0)
    add_157 = torch.ops.aten.add.Tensor(arange_8, 2)
    ge_37 = torch.ops.aten.ge.Scalar(add_157, 0);  add_157 = None
    add_158 = torch.ops.aten.add.Tensor(arange_8, 2)
    lt_25 = torch.ops.aten.lt.Scalar(add_158, 5);  add_158 = None
    bitwise_and_56 = torch.ops.aten.bitwise_and.Tensor(ge_37, lt_25);  ge_37 = lt_25 = None
    _to_copy_86 = torch.ops.aten._to_copy.default(bitwise_and_56, dtype = torch.float32);  bitwise_and_56 = None
    roll_25 = torch.ops.aten.roll.default(transpose_18, [-2], [2])
    mul_190 = torch.ops.aten.mul.Tensor(mul_189, roll_25);  mul_189 = roll_25 = None
    mul_191 = torch.ops.aten.mul.Tensor(mul_190, _to_copy_86);  mul_190 = _to_copy_86 = None
    add_159 = torch.ops.aten.add.Tensor(add_156, mul_191);  add_156 = None
    add_160 = torch.ops.aten.add.Tensor(arange_8, 3)
    ge_38 = torch.ops.aten.ge.Scalar(add_160, 0);  add_160 = None
    add_161 = torch.ops.aten.add.Tensor(arange_8, 3)
    lt_26 = torch.ops.aten.lt.Scalar(add_161, 5);  add_161 = None
    bitwise_and_57 = torch.ops.aten.bitwise_and.Tensor(ge_38, lt_26);  ge_38 = lt_26 = None
    _to_copy_87 = torch.ops.aten._to_copy.default(bitwise_and_57, dtype = torch.float32);  bitwise_and_57 = None
    roll_26 = torch.ops.aten.roll.default(transpose_18, [-3], [2])
    mul_192 = torch.ops.aten.mul.Tensor(mul_191, roll_26);  mul_191 = roll_26 = None
    mul_193 = torch.ops.aten.mul.Tensor(mul_192, _to_copy_87);  mul_192 = _to_copy_87 = None
    add_162 = torch.ops.aten.add.Tensor(add_159, mul_193);  add_159 = None
    add_163 = torch.ops.aten.add.Tensor(arange_8, 4)
    ge_39 = torch.ops.aten.ge.Scalar(add_163, 0);  add_163 = None
    add_164 = torch.ops.aten.add.Tensor(arange_8, 4)
    lt_27 = torch.ops.aten.lt.Scalar(add_164, 5);  add_164 = None
    bitwise_and_58 = torch.ops.aten.bitwise_and.Tensor(ge_39, lt_27);  ge_39 = lt_27 = None
    _to_copy_88 = torch.ops.aten._to_copy.default(bitwise_and_58, dtype = torch.float32);  bitwise_and_58 = None
    roll_27 = torch.ops.aten.roll.default(transpose_18, [-4], [2])
    mul_194 = torch.ops.aten.mul.Tensor(mul_193, roll_27);  mul_193 = roll_27 = None
    mul_195 = torch.ops.aten.mul.Tensor(mul_194, _to_copy_88);  mul_194 = _to_copy_88 = None
    add_165 = torch.ops.aten.add.Tensor(add_162, mul_195);  add_162 = mul_195 = None
    ones_like_10 = torch.ops.aten.ones_like.default(transpose_18, pin_memory = False)
    add_166 = torch.ops.aten.add.Tensor(arange_8, -1)
    ge_40 = torch.ops.aten.ge.Scalar(add_166, 0);  add_166 = None
    add_167 = torch.ops.aten.add.Tensor(arange_8, -1)
    lt_28 = torch.ops.aten.lt.Scalar(add_167, 5);  add_167 = None
    bitwise_and_59 = torch.ops.aten.bitwise_and.Tensor(ge_40, lt_28);  ge_40 = lt_28 = None
    _to_copy_89 = torch.ops.aten._to_copy.default(bitwise_and_59, dtype = torch.float32);  bitwise_and_59 = None
    roll_28 = torch.ops.aten.roll.default(transpose_18, [1], [2])
    mul_196 = torch.ops.aten.mul.Tensor(ones_like_10, roll_28);  ones_like_10 = roll_28 = None
    mul_197 = torch.ops.aten.mul.Tensor(mul_196, _to_copy_89);  mul_196 = _to_copy_89 = None
    add_168 = torch.ops.aten.add.Tensor(add_165, mul_197);  add_165 = None
    add_169 = torch.ops.aten.add.Tensor(arange_8, -2)
    ge_41 = torch.ops.aten.ge.Scalar(add_169, 0);  add_169 = None
    add_170 = torch.ops.aten.add.Tensor(arange_8, -2)
    lt_29 = torch.ops.aten.lt.Scalar(add_170, 5);  add_170 = None
    bitwise_and_60 = torch.ops.aten.bitwise_and.Tensor(ge_41, lt_29);  ge_41 = lt_29 = None
    _to_copy_90 = torch.ops.aten._to_copy.default(bitwise_and_60, dtype = torch.float32);  bitwise_and_60 = None
    roll_29 = torch.ops.aten.roll.default(transpose_18, [2], [2])
    mul_198 = torch.ops.aten.mul.Tensor(mul_197, roll_29);  mul_197 = roll_29 = None
    mul_199 = torch.ops.aten.mul.Tensor(mul_198, _to_copy_90);  mul_198 = _to_copy_90 = None
    add_171 = torch.ops.aten.add.Tensor(add_168, mul_199);  add_168 = None
    add_172 = torch.ops.aten.add.Tensor(arange_8, -3)
    ge_42 = torch.ops.aten.ge.Scalar(add_172, 0);  add_172 = None
    add_173 = torch.ops.aten.add.Tensor(arange_8, -3)
    lt_30 = torch.ops.aten.lt.Scalar(add_173, 5);  add_173 = None
    bitwise_and_61 = torch.ops.aten.bitwise_and.Tensor(ge_42, lt_30);  ge_42 = lt_30 = None
    _to_copy_91 = torch.ops.aten._to_copy.default(bitwise_and_61, dtype = torch.float32);  bitwise_and_61 = None
    roll_30 = torch.ops.aten.roll.default(transpose_18, [3], [2])
    mul_200 = torch.ops.aten.mul.Tensor(mul_199, roll_30);  mul_199 = roll_30 = None
    mul_201 = torch.ops.aten.mul.Tensor(mul_200, _to_copy_91);  mul_200 = _to_copy_91 = None
    add_174 = torch.ops.aten.add.Tensor(add_171, mul_201);  add_171 = None
    add_175 = torch.ops.aten.add.Tensor(arange_8, -4)
    ge_43 = torch.ops.aten.ge.Scalar(add_175, 0);  add_175 = None
    add_176 = torch.ops.aten.add.Tensor(arange_8, -4)
    lt_31 = torch.ops.aten.lt.Scalar(add_176, 5);  add_176 = None
    bitwise_and_62 = torch.ops.aten.bitwise_and.Tensor(ge_43, lt_31);  ge_43 = lt_31 = None
    _to_copy_92 = torch.ops.aten._to_copy.default(bitwise_and_62, dtype = torch.float32);  bitwise_and_62 = None
    roll_31 = torch.ops.aten.roll.default(transpose_18, [4], [2]);  transpose_18 = None
    mul_202 = torch.ops.aten.mul.Tensor(mul_201, roll_31);  mul_201 = roll_31 = None
    mul_203 = torch.ops.aten.mul.Tensor(mul_202, _to_copy_92);  mul_202 = _to_copy_92 = None
    add_177 = torch.ops.aten.add.Tensor(add_174, mul_203);  add_174 = mul_203 = None
    gt_40 = torch.ops.aten.gt.Scalar(add_177, 0)
    _to_copy_93 = torch.ops.aten._to_copy.default(gt_40, dtype = torch.float32);  gt_40 = None
    add_178 = torch.ops.aten.add.Tensor(add_177, _to_copy_93);  add_177 = _to_copy_93 = None
    transpose_19 = torch.ops.aten.transpose.int(add_178, 1, 2);  add_178 = None
    add_179 = torch.ops.aten.add.Tensor(add_153, transpose_19)
    clamp_min_12 = torch.ops.aten.clamp_min.default(add_179, 1);  add_179 = None
    unsqueeze_153 = torch.ops.aten.unsqueeze.default(arange_8, 1)
    index_20 = torch.ops.aten.index.Tensor(clamp_min_12, [None, unsqueeze_153, remainder_5]);  clamp_min_12 = unsqueeze_153 = None
    sum_92 = torch.ops.aten.sum.dim_IntList(view_148, [2])
    slice_104 = torch.ops.aten.slice.Tensor(slice_102, 1, 25, 50)
    view_149 = torch.ops.aten.view.default(slice_104, [-1, 5, 5]);  slice_104 = None
    slice_105 = torch.ops.aten.slice.Tensor(slice_102, 1, 50, 55);  slice_102 = None
    rsub_5 = torch.ops.aten.rsub.Scalar(slice_105, 1);  slice_105 = None
    add_180 = torch.ops.aten.add.Tensor(arange_8, 1)
    mul_204 = torch.ops.aten.mul.Tensor(rsub_5, add_180);  rsub_5 = add_180 = None
    round_18 = torch.ops.aten.round.default(mul_204);  mul_204 = None
    bitwise_not_27 = torch.ops.aten.bitwise_not.default(gt_38)
    sum_93 = torch.ops.aten.sum.dim_IntList(view_149, [2], True)
    eq_35 = torch.ops.aten.eq.Scalar(sum_93, 0);  sum_93 = None
    gt_41 = torch.ops.aten.gt.Scalar(view_149, 0);  view_149 = None
    bitwise_or_6 = torch.ops.aten.bitwise_or.Tensor(eq_35, gt_41);  eq_35 = gt_41 = None
    bitwise_and_63 = torch.ops.aten.bitwise_and.Tensor(bitwise_not_27, bitwise_or_6);  bitwise_not_27 = bitwise_or_6 = None
    unsqueeze_154 = torch.ops.aten.unsqueeze.default(round_18, 2)
    gt_42 = torch.ops.aten.gt.Scalar(unsqueeze_154, 0);  unsqueeze_154 = None
    bitwise_and_64 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_63, gt_42);  bitwise_and_63 = gt_42 = None
    unsqueeze_155 = torch.ops.aten.unsqueeze.default(sum_92, 2)
    eq_36 = torch.ops.aten.eq.Scalar(unsqueeze_155, 4);  unsqueeze_155 = None
    _to_copy_94 = torch.ops.aten._to_copy.default(eq_36, dtype = torch.float32);  eq_36 = None
    mul_205 = torch.ops.aten.mul.Tensor(_to_copy_94, 2);  _to_copy_94 = None
    sum_94 = torch.ops.aten.sum.dim_IntList(view_148, [1]);  view_148 = None
    index_21 = torch.ops.aten.index.Tensor(sum_94, [None, remainder_5]);  sum_94 = None
    eq_37 = torch.ops.aten.eq.Scalar(index_21, 4);  index_21 = None
    _to_copy_95 = torch.ops.aten._to_copy.default(eq_37, dtype = torch.float32);  eq_37 = None
    mul_206 = torch.ops.aten.mul.Tensor(_to_copy_95, 7);  _to_copy_95 = None
    add_181 = torch.ops.aten.add.Tensor(mul_205, mul_206);  mul_205 = mul_206 = None
    sum_95 = torch.ops.aten.sum.dim_IntList(gt_38, [1], True);  gt_38 = None
    eq_38 = torch.ops.aten.eq.Scalar(sum_95, 4);  sum_95 = None
    _to_copy_96 = torch.ops.aten._to_copy.default(eq_38, dtype = torch.float32);  eq_38 = None
    mul_207 = torch.ops.aten.mul.Tensor(_to_copy_96, 10);  _to_copy_96 = None
    add_182 = torch.ops.aten.add.Tensor(add_181, mul_207);  add_181 = mul_207 = None
    mul_208 = torch.ops.aten.mul.Tensor(add_153, transpose_19);  add_153 = transpose_19 = None
    gt_43 = torch.ops.aten.gt.Scalar(mul_208, 0);  mul_208 = None
    unsqueeze_156 = torch.ops.aten.unsqueeze.default(arange_8, 1);  arange_8 = None
    index_22 = torch.ops.aten.index.Tensor(gt_43, [None, unsqueeze_156, remainder_5]);  gt_43 = unsqueeze_156 = remainder_5 = index_22 = None
    index_23 = torch.ops.aten.index.Tensor(round_16, [None, floor_divide, floor_divide_1])
    index_24 = torch.ops.aten.index.Tensor(round_17, [None, clamp_max])
    remainder_6 = torch.ops.aten.remainder.Scalar(arange_6, 6);  arange_6 = None
    lt_32 = torch.ops.aten.lt.Scalar(remainder_6, 5);  remainder_6 = None
    ge_44 = torch.ops.aten.ge.Tensor(index_23, index_24)
    bitwise_and_65 = torch.ops.aten.bitwise_and.Tensor(ge_44, lt_32);  ge_44 = None
    sub_31 = torch.ops.aten.sub.Tensor(index_23, index_24)
    clamp_min_13 = torch.ops.aten.clamp_min.default(sub_31, 0.0);  sub_31 = None
    where_10 = torch.ops.aten.where.self(lt_32, clamp_min_13, index_23);  clamp_min_13 = None
    select_92 = torch.ops.aten.select.int(x_1, 1, 164)
    unsqueeze_157 = torch.ops.aten.unsqueeze.default(select_92, 1);  select_92 = None
    eq_39 = torch.ops.aten.eq.Scalar(floor_divide, 5)
    mul_209 = torch.ops.aten.mul.Tensor(eq_39, unsqueeze_157);  eq_39 = None
    select_93 = torch.ops.aten.select.int(x_1, 1, 90)
    unsqueeze_158 = torch.ops.aten.unsqueeze.default(select_93, 1);  select_93 = None
    mul_210 = torch.ops.aten.mul.Tensor(unsqueeze_158, 7);  unsqueeze_158 = None
    round_19 = torch.ops.aten.round.default(mul_210);  mul_210 = None
    _to_copy_97 = torch.ops.aten._to_copy.default(round_19, dtype = torch.int64);  round_19 = None
    _to_copy_98 = torch.ops.aten._to_copy.default(where_10, dtype = torch.int64);  where_10 = None
    add_183 = torch.ops.aten.add.Tensor(_to_copy_97, _to_copy_98);  _to_copy_98 = None
    _to_copy_99 = torch.ops.aten._to_copy.default(mul_209, dtype = torch.int64)
    add_184 = torch.ops.aten.add.Tensor(add_183, _to_copy_99);  add_183 = _to_copy_99 = None
    clamp_max_1 = torch.ops.aten.clamp_max.default(add_184, 7);  add_184 = None
    _tensor_constant22 = self._tensor_constant22
    index_25 = torch.ops.aten.index.Tensor(_tensor_constant22, [clamp_max_1]);  _tensor_constant22 = clamp_max_1 = None
    _tensor_constant22_1 = self._tensor_constant22
    index_26 = torch.ops.aten.index.Tensor(_tensor_constant22_1, [_to_copy_97]);  _tensor_constant22_1 = _to_copy_97 = None
    sub_32 = torch.ops.aten.sub.Tensor(index_25, index_26);  index_25 = index_26 = None
    index_27 = torch.ops.aten.index.Tensor(index_16, [None, clamp_max, floor_divide_1]);  index_16 = None
    mul_211 = torch.ops.aten.mul.Tensor(index_27, lt_32);  index_27 = lt_32 = None
    unsqueeze_159 = torch.ops.aten.unsqueeze.default(bitwise_and_64, 1)
    unsqueeze_160 = torch.ops.aten.unsqueeze.default(round_16, 2)
    unsqueeze_161 = torch.ops.aten.unsqueeze.default(round_18, 1)
    unsqueeze_162 = torch.ops.aten.unsqueeze.default(unsqueeze_161, 3);  unsqueeze_161 = None
    ge_45 = torch.ops.aten.ge.Tensor(unsqueeze_160, unsqueeze_162);  unsqueeze_160 = unsqueeze_162 = None
    bitwise_and_66 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_159, ge_45);  unsqueeze_159 = ge_45 = None
    mul_212 = torch.ops.aten.mul.Tensor(add_182, 0.55);  add_182 = None
    add_185 = torch.ops.aten.add.Tensor(index_20, mul_212);  index_20 = mul_212 = None
    unsqueeze_163 = torch.ops.aten.unsqueeze.default(add_185, 1);  add_185 = None
    mul_213 = torch.ops.aten.mul.Tensor(bitwise_and_66, unsqueeze_163)
    amax_20 = torch.ops.aten.amax.default(mul_213, [2]);  mul_213 = None
    index_28 = torch.ops.aten.index.Tensor(amax_20, [None, floor_divide, floor_divide_1]);  amax_20 = None
    slice_106 = torch.ops.aten.slice.Tensor(round_16, 1, 0, 5)
    slice_107 = torch.ops.aten.slice.Tensor(round_16, 1, 5, 9223372036854775807)
    add_186 = torch.ops.aten.add.Tensor(slice_106, slice_107);  slice_106 = slice_107 = None
    slice_108 = torch.ops.aten.slice.Tensor(round_16, 1, 5, 9223372036854775807);  round_16 = None
    cat_58 = torch.ops.aten.cat.default([add_186, slice_108], 1);  add_186 = slice_108 = None
    unsqueeze_164 = torch.ops.aten.unsqueeze.default(bitwise_and_64, 1);  bitwise_and_64 = None
    unsqueeze_165 = torch.ops.aten.unsqueeze.default(cat_58, 2);  cat_58 = None
    unsqueeze_166 = torch.ops.aten.unsqueeze.default(round_18, 1)
    unsqueeze_167 = torch.ops.aten.unsqueeze.default(unsqueeze_166, 3);  unsqueeze_166 = None
    ge_46 = torch.ops.aten.ge.Tensor(unsqueeze_165, unsqueeze_167);  unsqueeze_165 = unsqueeze_167 = None
    bitwise_and_67 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_164, ge_46);  unsqueeze_164 = ge_46 = None
    mul_214 = torch.ops.aten.mul.Tensor(bitwise_and_67, unsqueeze_163);  bitwise_and_67 = None
    amax_21 = torch.ops.aten.amax.default(mul_214, [2]);  mul_214 = None
    mul_215 = torch.ops.aten.mul.Tensor(bitwise_and_66, unsqueeze_163);  bitwise_and_66 = unsqueeze_163 = None
    amax_22 = torch.ops.aten.amax.default(mul_215, [2]);  mul_215 = None
    select_94 = torch.ops.aten.select.int(amax_22, 1, 5);  amax_22 = None
    unsqueeze_168 = torch.ops.aten.unsqueeze.default(floor_divide_1, 1)
    arange_9 = torch.ops.aten.arange.default(5, device = device(type='cpu'), pin_memory = False)
    eq_40 = torch.ops.aten.eq.Tensor(unsqueeze_168, arange_9);  unsqueeze_168 = arange_9 = None
    unsqueeze_169 = torch.ops.aten.unsqueeze.default(select_94, 1);  select_94 = None
    ne_1 = torch.ops.aten.ne.Scalar(floor_divide, 5)
    unsqueeze_170 = torch.ops.aten.unsqueeze.default(ne_1, 0);  ne_1 = None
    unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, 2);  unsqueeze_170 = None
    mul_216 = torch.ops.aten.mul.Tensor(unsqueeze_169, unsqueeze_171);  unsqueeze_169 = unsqueeze_171 = None
    index_29 = torch.ops.aten.index.Tensor(amax_21, [None, floor_divide]);  amax_21 = floor_divide = None
    where_11 = torch.ops.aten.where.self(eq_40, mul_216, index_29);  eq_40 = mul_216 = index_29 = None
    amax_23 = torch.ops.aten.amax.default(where_11, [2]);  where_11 = None
    select_95 = torch.ops.aten.select.int(x_1, 1, 91)
    unsqueeze_172 = torch.ops.aten.unsqueeze.default(select_95, 1);  select_95 = None
    select_96 = torch.ops.aten.select.int(x_1, 1, 153)
    unsqueeze_173 = torch.ops.aten.unsqueeze.default(select_96, 1);  select_96 = None
    sub_33 = torch.ops.aten.sub.Tensor(unsqueeze_172, unsqueeze_173);  unsqueeze_172 = unsqueeze_173 = None
    mul_217 = torch.ops.aten.mul.Tensor(sub_33, 200);  sub_33 = None
    round_20 = torch.ops.aten.round.default(mul_217);  mul_217 = None
    abs_2 = torch.ops.aten.abs.default(round_20)
    le_2 = torch.ops.aten.le.Scalar(abs_2, 2);  abs_2 = None
    _to_copy_100 = torch.ops.aten._to_copy.default(le_2, dtype = torch.float32);  le_2 = None
    select_97 = torch.ops.aten.select.int(x_1, 1, 170)
    unsqueeze_174 = torch.ops.aten.unsqueeze.default(select_97, 1);  select_97 = None
    ge_47 = torch.ops.aten.ge.Scalar(unsqueeze_174, 0.4);  unsqueeze_174 = None
    _to_copy_101 = torch.ops.aten._to_copy.default(ge_47, dtype = torch.float32);  ge_47 = None
    select_98 = torch.ops.aten.select.int(x_1, 1, 165)
    unsqueeze_175 = torch.ops.aten.unsqueeze.default(select_98, 1);  select_98 = None
    rsub_6 = torch.ops.aten.rsub.Scalar(unsqueeze_157, 1)
    mul_218 = torch.ops.aten.mul.Tensor(unsqueeze_175, rsub_6);  unsqueeze_175 = rsub_6 = None
    eq_41 = torch.ops.aten.eq.Scalar(sum_88, 4)
    eq_42 = torch.ops.aten.eq.Scalar(round_17, 0);  round_17 = None
    bitwise_and_68 = torch.ops.aten.bitwise_and.Tensor(eq_41, eq_42);  eq_41 = eq_42 = None
    any_20 = torch.ops.aten.any.dim(bitwise_and_68, 1, True);  bitwise_and_68 = None
    eq_43 = torch.ops.aten.eq.Scalar(sum_92, 4)
    eq_44 = torch.ops.aten.eq.Scalar(round_18, 0);  round_18 = None
    bitwise_and_69 = torch.ops.aten.bitwise_and.Tensor(eq_43, eq_44);  eq_43 = eq_44 = None
    any_21 = torch.ops.aten.any.dim(bitwise_and_69, 1, True);  bitwise_and_69 = None
    bitwise_or_7 = torch.ops.aten.bitwise_or.Tensor(any_20, any_21);  any_20 = any_21 = None
    div_79 = torch.ops.aten.div.Tensor(mul_211, 8.0)
    mul_219 = torch.ops.aten.mul.Tensor(mul_211, bitwise_and_65)
    div_80 = torch.ops.aten.div.Tensor(mul_219, 8.0);  mul_219 = None
    index_30 = torch.ops.aten.index.Tensor(add_127, [None, clamp_max, floor_divide_1]);  add_127 = None
    mul_220 = torch.ops.aten.mul.Tensor(index_30, bitwise_and_65);  index_30 = None
    div_81 = torch.ops.aten.div.Tensor(mul_220, 12.0);  mul_220 = None
    index_31 = torch.ops.aten.index.Tensor(index_18, [None, clamp_max, floor_divide_1]);  index_18 = floor_divide_1 = None
    mul_221 = torch.ops.aten.mul.Tensor(index_31, bitwise_and_65);  index_31 = None
    index_32 = torch.ops.aten.index.Tensor(sum_88, [None, clamp_max]);  clamp_max = None
    eq_45 = torch.ops.aten.eq.Scalar(index_32, 4);  index_32 = None
    bitwise_and_70 = torch.ops.aten.bitwise_and.Tensor(eq_45, bitwise_and_65);  eq_45 = None
    div_82 = torch.ops.aten.div.Tensor(sub_32, 7.0)
    mul_222 = torch.ops.aten.mul.Tensor(mul_211, bitwise_and_65);  mul_211 = bitwise_and_65 = None
    sub_34 = torch.ops.aten.sub.Tensor(mul_222, sub_32);  mul_222 = sub_32 = None
    div_83 = torch.ops.aten.div.Tensor(sub_34, 8.0);  sub_34 = None
    div_84 = torch.ops.aten.div.Tensor(index_28, 10.0)
    div_85 = torch.ops.aten.div.Tensor(amax_23, 10.0)
    sub_35 = torch.ops.aten.sub.Tensor(index_28, amax_23);  index_28 = amax_23 = None
    div_86 = torch.ops.aten.div.Tensor(sub_35, 10.0);  sub_35 = None
    sub_36 = torch.ops.aten.sub.Tensor(index_24, index_23);  index_24 = index_23 = None
    clamp_min_14 = torch.ops.aten.clamp_min.default(sub_36, 0.0);  sub_36 = None
    div_87 = torch.ops.aten.div.Tensor(clamp_min_14, 5.0);  clamp_min_14 = None
    div_88 = torch.ops.aten.div.Tensor(round_20, 10.0);  round_20 = None
    clamp_10 = torch.ops.aten.clamp.default(div_88, -2.0, 2.0);  div_88 = None
    mul_223 = torch.ops.aten.mul.Tensor(_to_copy_101, _to_copy_100)
    select_99 = torch.ops.aten.select.int(x_1, 1, 152)
    unsqueeze_176 = torch.ops.aten.unsqueeze.default(select_99, 1);  select_99 = None
    select_100 = torch.ops.aten.select.int(x_1, 1, 90);  x_1 = None
    unsqueeze_177 = torch.ops.aten.unsqueeze.default(select_100, 1);  select_100 = None
    eq_46 = torch.ops.aten.eq.Scalar(sum_88, 4);  sum_88 = None
    any_22 = torch.ops.aten.any.dim(eq_46, 1, True);  eq_46 = None
    eq_47 = torch.ops.aten.eq.Scalar(sum_92, 4);  sum_92 = None
    any_23 = torch.ops.aten.any.dim(eq_47, 1, True);  eq_47 = None
    mul_224 = torch.ops.aten.mul.Tensor(mul_209, _to_copy_101)
    expand_43 = torch.ops.aten.expand.default(div_79, [1, 180]);  div_79 = None
    expand_44 = torch.ops.aten.expand.default(div_80, [1, 180]);  div_80 = None
    expand_45 = torch.ops.aten.expand.default(div_81, [1, 180]);  div_81 = None
    _to_copy_102 = torch.ops.aten._to_copy.default(mul_221, dtype = torch.float32);  mul_221 = None
    expand_46 = torch.ops.aten.expand.default(_to_copy_102, [1, 180]);  _to_copy_102 = None
    _to_copy_103 = torch.ops.aten._to_copy.default(bitwise_and_70, dtype = torch.float32);  bitwise_and_70 = None
    expand_47 = torch.ops.aten.expand.default(_to_copy_103, [1, 180]);  _to_copy_103 = None
    expand_48 = torch.ops.aten.expand.default(div_82, [1, 180]);  div_82 = None
    expand_49 = torch.ops.aten.expand.default(div_83, [1, 180]);  div_83 = None
    expand_50 = torch.ops.aten.expand.default(div_84, [1, 180]);  div_84 = None
    expand_51 = torch.ops.aten.expand.default(div_85, [1, 180]);  div_85 = None
    expand_52 = torch.ops.aten.expand.default(div_86, [1, 180]);  div_86 = None
    expand_53 = torch.ops.aten.expand.default(div_87, [1, 180]);  div_87 = None
    expand_54 = torch.ops.aten.expand.default(mul_209, [1, 180]);  mul_209 = None
    expand_55 = torch.ops.aten.expand.default(unsqueeze_157, [1, 180]);  unsqueeze_157 = None
    expand_56 = torch.ops.aten.expand.default(mul_218, [1, 180]);  mul_218 = None
    expand_57 = torch.ops.aten.expand.default(clamp_10, [1, 180]);  clamp_10 = None
    expand_58 = torch.ops.aten.expand.default(_to_copy_100, [1, 180]);  _to_copy_100 = None
    expand_59 = torch.ops.aten.expand.default(_to_copy_101, [1, 180]);  _to_copy_101 = None
    expand_60 = torch.ops.aten.expand.default(mul_223, [1, 180]);  mul_223 = None
    _to_copy_104 = torch.ops.aten._to_copy.default(bitwise_or_7, dtype = torch.float32);  bitwise_or_7 = None
    expand_61 = torch.ops.aten.expand.default(_to_copy_104, [1, 180]);  _to_copy_104 = None
    expand_62 = torch.ops.aten.expand.default(unsqueeze_176, [1, 180]);  unsqueeze_176 = None
    expand_63 = torch.ops.aten.expand.default(unsqueeze_177, [1, 180]);  unsqueeze_177 = None
    _to_copy_105 = torch.ops.aten._to_copy.default(any_22, dtype = torch.float32);  any_22 = None
    expand_64 = torch.ops.aten.expand.default(_to_copy_105, [1, 180]);  _to_copy_105 = None
    _to_copy_106 = torch.ops.aten._to_copy.default(any_23, dtype = torch.float32);  any_23 = None
    expand_65 = torch.ops.aten.expand.default(_to_copy_106, [1, 180]);  _to_copy_106 = None
    expand_66 = torch.ops.aten.expand.default(mul_224, [1, 180]);  mul_224 = None
    stack_13 = torch.ops.aten.stack.default([expand_43, expand_44, expand_45, expand_46, expand_47, expand_48, expand_49, expand_50, expand_51, expand_52, expand_53, expand_54, expand_55, expand_56, expand_57, expand_58, expand_59, expand_60, expand_61, expand_62, expand_63, expand_64, expand_65, expand_66], 2);  expand_43 = expand_44 = expand_45 = expand_46 = expand_47 = expand_48 = expand_49 = expand_50 = expand_51 = expand_52 = expand_53 = expand_54 = expand_55 = expand_56 = expand_57 = expand_58 = expand_59 = expand_60 = expand_61 = expand_62 = expand_63 = expand_64 = expand_65 = expand_66 = None
    mul_225 = torch.ops.aten.mul.Tensor(scatter_add_, 0.4)
    mul_226 = torch.ops.aten.mul.Tensor(scatter_add__1, 0.6)
    add_187 = torch.ops.aten.add.Tensor(mul_225, mul_226);  mul_225 = mul_226 = None
    unsqueeze_178 = torch.ops.aten.unsqueeze.default(mode_1, 1)
    zeros_like_7 = torch.ops.aten.zeros_like.default(pi_1, pin_memory = False)
    scatter_add__2 = torch.ops.aten.scatter_add_.default(zeros_like_7, 1, rep_1, pi_1);  zeros_like_7 = pi_1 = None
    where_12 = torch.ops.aten.where.self(unsqueeze_178, scatter_add__2, add_187);  unsqueeze_178 = scatter_add__2 = None
    unsqueeze_179 = torch.ops.aten.unsqueeze.default(raw_1, 1);  raw_1 = None
    gather_14 = torch.ops.aten.gather.default(rep_1, 1, unsqueeze_179);  rep_1 = unsqueeze_179 = None
    view_150 = torch.ops.aten.view.default(gather_14, [1]);  gather_14 = None
    argmax_2 = torch.ops.aten.argmax.default(add_187, 1)
    where_13 = torch.ops.aten.where.self(mode_1, view_150, argmax_2);  view_150 = argmax_2 = None
    select_101 = torch.ops.aten.select.int(stack_10, 1, 4)
    where_14 = torch.ops.aten.where.self(mode_1, val_1, select_101);  val_1 = select_101 = None
    sub_37 = torch.ops.aten.sub.Tensor(where_12, where_12)
    abs_3 = torch.ops.aten.abs.default(sub_37);  sub_37 = None
    sum_96 = torch.ops.aten.sum.dim_IntList(abs_3, [1]);  abs_3 = None
    mul_227 = torch.ops.aten.mul.Tensor(sum_96, 0.5);  sum_96 = None
    abs_4 = torch.ops.aten.abs.default(where_14)
    sub_38 = torch.ops.aten.sub.Tensor(where_14, where_14)
    topk_3 = torch.ops.aten.topk.default(where_12, 2, 1)
    getitem_54 = topk_3[0]
    getitem_55 = topk_3[1];  topk_3 = getitem_55 = None
    select_102 = torch.ops.aten.select.int(getitem_54, 1, 0)
    select_103 = torch.ops.aten.select.int(getitem_54, 1, 1);  getitem_54 = None
    sub_39 = torch.ops.aten.sub.Tensor(select_102, select_103);  select_102 = select_103 = None
    clamp_min_15 = torch.ops.aten.clamp_min.default(where_12, 1e-20)
    log_3 = torch.ops.aten.log.default(clamp_min_15);  clamp_min_15 = None
    mul_228 = torch.ops.aten.mul.Tensor(where_12, log_3);  log_3 = None
    sum_97 = torch.ops.aten.sum.dim_IntList(mul_228, [1]);  mul_228 = None
    neg_13 = torch.ops.aten.neg.default(sum_97);  sum_97 = None
    div_89 = torch.ops.aten.div.Tensor(neg_13, 4.0);  neg_13 = None
    topk_4 = torch.ops.aten.topk.default(where_12, 2, 1)
    getitem_56 = topk_4[0]
    getitem_57 = topk_4[1];  topk_4 = getitem_57 = None
    select_104 = torch.ops.aten.select.int(getitem_56, 1, 0)
    select_105 = torch.ops.aten.select.int(getitem_56, 1, 1);  getitem_56 = None
    sub_40 = torch.ops.aten.sub.Tensor(select_104, select_105);  select_104 = select_105 = None
    clamp_min_16 = torch.ops.aten.clamp_min.default(where_12, 1e-20)
    log_4 = torch.ops.aten.log.default(clamp_min_16);  clamp_min_16 = None
    mul_229 = torch.ops.aten.mul.Tensor(where_12, log_4);  log_4 = None
    sum_98 = torch.ops.aten.sum.dim_IntList(mul_229, [1]);  mul_229 = None
    neg_14 = torch.ops.aten.neg.default(sum_98);  sum_98 = None
    div_90 = torch.ops.aten.div.Tensor(neg_14, 4.0);  neg_14 = None
    ne_2 = torch.ops.aten.ne.Tensor(where_13, where_13)
    _to_copy_107 = torch.ops.aten._to_copy.default(ne_2, dtype = torch.float32);  ne_2 = None
    argmax_3 = torch.ops.aten.argmax.default(scatter_add_, 1)
    ne_3 = torch.ops.aten.ne.Tensor(where_13, argmax_3);  argmax_3 = None
    _to_copy_108 = torch.ops.aten._to_copy.default(ne_3, dtype = torch.float32);  ne_3 = None
    argmax_4 = torch.ops.aten.argmax.default(where_12, 1)
    ne_4 = torch.ops.aten.ne.Tensor(where_13, argmax_4);  argmax_4 = None
    _to_copy_109 = torch.ops.aten._to_copy.default(ne_4, dtype = torch.float32);  ne_4 = None
    argmax_5 = torch.ops.aten.argmax.default(scatter_add__1, 1)
    ne_5 = torch.ops.aten.ne.Tensor(where_13, argmax_5);  argmax_5 = None
    _to_copy_110 = torch.ops.aten._to_copy.default(ne_5, dtype = torch.float32);  ne_5 = None
    sub_41 = torch.ops.aten.sub.Tensor(where_12, scatter_add_)
    abs_5 = torch.ops.aten.abs.default(sub_41);  sub_41 = None
    sum_99 = torch.ops.aten.sum.dim_IntList(abs_5, [1]);  abs_5 = None
    mul_230 = torch.ops.aten.mul.Tensor(sum_99, 0.5);  sum_99 = None
    unsqueeze_180 = torch.ops.aten.unsqueeze.default(where_13, 1)
    gather_15 = torch.ops.aten.gather.default(where_12, 1, unsqueeze_180);  unsqueeze_180 = None
    view_151 = torch.ops.aten.view.default(gather_15, [1]);  gather_15 = None
    unsqueeze_181 = torch.ops.aten.unsqueeze.default(where_13, 1)
    gather_16 = torch.ops.aten.gather.default(scatter_add_, 1, unsqueeze_181);  unsqueeze_181 = None
    view_152 = torch.ops.aten.view.default(gather_16, [1]);  gather_16 = None
    full_like = torch.ops.aten.full_like.default(where_14, 0.0, pin_memory = False)
    stack_14 = torch.ops.aten.stack.default([where_14, abs_4, sub_38, mul_227, sub_39, div_89, sub_40, div_90, _to_copy_107, _to_copy_108, _to_copy_109, _to_copy_110, mul_230, view_151, view_152, full_like], 1);  where_14 = abs_4 = sub_38 = mul_227 = sub_39 = div_89 = sub_40 = div_90 = _to_copy_107 = _to_copy_108 = _to_copy_109 = _to_copy_110 = mul_230 = view_151 = view_152 = full_like = None
    cat_59 = torch.ops.aten.cat.default([stack_10, stack_14], 1);  stack_10 = stack_14 = None
    add_188 = torch.ops.aten.add.Tensor(where_12, where_12)
    add_189 = torch.ops.aten.add.Tensor(add_188, scatter_add_);  add_188 = None
    add_190 = torch.ops.aten.add.Tensor(add_189, scatter_add__1);  add_189 = None
    stack_15 = torch.ops.aten.stack.default([where_13, where_13], 1)
    full = torch.ops.aten.full.default([1, 2], 5.0, device = device(type='cpu'), pin_memory = False)
    scatter_add__3 = torch.ops.aten.scatter_add_.default(add_190, 1, stack_15, full);  add_190 = stack_15 = full = None
    bitwise_not_28 = torch.ops.aten.bitwise_not.default(bitwise_and_20)
    masked_fill_15 = torch.ops.aten.masked_fill.Scalar(scatter_add__3, bitwise_not_28, -1.0);  scatter_add__3 = bitwise_not_28 = None
    topk_5 = torch.ops.aten.topk.default(masked_fill_15, 24, 1);  masked_fill_15 = None
    getitem_58 = topk_5[0];  getitem_58 = None
    getitem_59 = topk_5[1];  topk_5 = None
    gather_17 = torch.ops.aten.gather.default(bitwise_and_20, 1, getitem_59);  bitwise_and_20 = None
    gather_18 = torch.ops.aten.gather.default(where_12, 1, getitem_59)
    clamp_min_17 = torch.ops.aten.clamp_min.default(gather_18, 1e-08)
    log_5 = torch.ops.aten.log.default(clamp_min_17);  clamp_min_17 = None
    clamp_min_18 = torch.ops.aten.clamp_min.default(log_5, -12.0);  log_5 = None
    div_91 = torch.ops.aten.div.Tensor(clamp_min_18, 6);  clamp_min_18 = None
    argmax_6 = torch.ops.aten.argmax.default(where_12, 1, True)
    eq_48 = torch.ops.aten.eq.Tensor(getitem_59, argmax_6);  argmax_6 = None
    _to_copy_111 = torch.ops.aten._to_copy.default(eq_48, dtype = torch.float32);  eq_48 = None
    gather_19 = torch.ops.aten.gather.default(where_12, 1, getitem_59)
    clamp_min_19 = torch.ops.aten.clamp_min.default(gather_19, 1e-08)
    log_6 = torch.ops.aten.log.default(clamp_min_19);  clamp_min_19 = None
    clamp_min_20 = torch.ops.aten.clamp_min.default(log_6, -12.0);  log_6 = None
    div_92 = torch.ops.aten.div.Tensor(clamp_min_20, 6);  clamp_min_20 = None
    argmax_7 = torch.ops.aten.argmax.default(where_12, 1, True)
    eq_49 = torch.ops.aten.eq.Tensor(getitem_59, argmax_7);  argmax_7 = None
    _to_copy_112 = torch.ops.aten._to_copy.default(eq_49, dtype = torch.float32);  eq_49 = None
    gather_20 = torch.ops.aten.gather.default(scatter_add_, 1, getitem_59)
    clamp_min_21 = torch.ops.aten.clamp_min.default(gather_20, 1e-08)
    log_7 = torch.ops.aten.log.default(clamp_min_21);  clamp_min_21 = None
    clamp_min_22 = torch.ops.aten.clamp_min.default(log_7, -12.0);  log_7 = None
    div_93 = torch.ops.aten.div.Tensor(clamp_min_22, 6);  clamp_min_22 = None
    argmax_8 = torch.ops.aten.argmax.default(scatter_add_, 1, True)
    eq_50 = torch.ops.aten.eq.Tensor(getitem_59, argmax_8);  argmax_8 = None
    _to_copy_113 = torch.ops.aten._to_copy.default(eq_50, dtype = torch.float32);  eq_50 = None
    gather_21 = torch.ops.aten.gather.default(scatter_add__1, 1, getitem_59)
    clamp_min_23 = torch.ops.aten.clamp_min.default(gather_21, 1e-08)
    log_8 = torch.ops.aten.log.default(clamp_min_23);  clamp_min_23 = None
    clamp_min_24 = torch.ops.aten.clamp_min.default(log_8, -12.0);  log_8 = None
    div_94 = torch.ops.aten.div.Tensor(clamp_min_24, 6);  clamp_min_24 = None
    argmax_9 = torch.ops.aten.argmax.default(scatter_add__1, 1, True)
    eq_51 = torch.ops.aten.eq.Tensor(getitem_59, argmax_9);  argmax_9 = None
    _to_copy_114 = torch.ops.aten._to_copy.default(eq_51, dtype = torch.float32);  eq_51 = None
    unsqueeze_182 = torch.ops.aten.unsqueeze.default(where_13, 1)
    eq_52 = torch.ops.aten.eq.Tensor(getitem_59, unsqueeze_182);  unsqueeze_182 = None
    _to_copy_115 = torch.ops.aten._to_copy.default(eq_52, dtype = torch.float32);  eq_52 = None
    unsqueeze_183 = torch.ops.aten.unsqueeze.default(where_13, 1);  where_13 = None
    eq_53 = torch.ops.aten.eq.Tensor(getitem_59, unsqueeze_183);  unsqueeze_183 = None
    _to_copy_116 = torch.ops.aten._to_copy.default(eq_53, dtype = torch.float32);  eq_53 = None
    floor_divide_2 = torch.ops.aten.floor_divide.default(getitem_59, 30)
    eq_54 = torch.ops.aten.eq.Scalar(floor_divide_2, 5);  floor_divide_2 = None
    _to_copy_117 = torch.ops.aten._to_copy.default(eq_54, dtype = torch.float32);  eq_54 = None
    floor_divide_3 = torch.ops.aten.floor_divide.default(getitem_59, 6)
    unsqueeze_184 = torch.ops.aten.unsqueeze.default(floor_divide_3, -1);  floor_divide_3 = None
    expand_67 = torch.ops.aten.expand.default(unsqueeze_184, [-1, -1, 47]);  unsqueeze_184 = None
    gather_22 = torch.ops.aten.gather.default(clamp_9, 1, expand_67);  clamp_9 = expand_67 = None
    stack_16 = torch.ops.aten.stack.default([gather_18, div_91, _to_copy_111, gather_19, div_92, _to_copy_112, gather_20, div_93, _to_copy_113, gather_21, div_94, _to_copy_114, _to_copy_115, _to_copy_116, _to_copy_117], 2);  gather_18 = div_91 = _to_copy_111 = gather_19 = div_92 = _to_copy_112 = gather_20 = div_93 = _to_copy_113 = gather_21 = div_94 = _to_copy_114 = _to_copy_115 = _to_copy_116 = _to_copy_117 = None
    remainder_7 = torch.ops.aten.remainder.Scalar(getitem_59, 6)
    zeros = torch.ops.aten.zeros.default([1, 24, 6], dtype = torch.int64, layout = torch.strided, device = device(type='cpu'))
    unsqueeze_185 = torch.ops.aten.unsqueeze.default(remainder_7, -1);  remainder_7 = None
    scatter_ = torch.ops.aten.scatter_.value(zeros, -1, unsqueeze_185, 1);  zeros = unsqueeze_185 = None
    _to_copy_118 = torch.ops.aten._to_copy.default(scatter_, dtype = torch.float32);  scatter_ = None
    cat_60 = torch.ops.aten.cat.default([stack_16, _to_copy_118, gather_22], 2);  stack_16 = _to_copy_118 = gather_22 = None
    remainder_8 = torch.ops.aten.remainder.Scalar(getitem_59, 6)
    floor_divide_4 = torch.ops.aten.floor_divide.default(getitem_59, 6)
    unsqueeze_186 = torch.ops.aten.unsqueeze.default(floor_divide_4, -1);  floor_divide_4 = None
    expand_68 = torch.ops.aten.expand.default(unsqueeze_186, [-1, -1, 9]);  unsqueeze_186 = None
    gather_23 = torch.ops.aten.gather.default(view_144, 1, expand_68);  view_144 = expand_68 = None
    select_106 = torch.ops.aten.select.int(gather_23, 2, 7)
    mul_231 = torch.ops.aten.mul.Tensor(select_106, 10);  select_106 = None
    round_21 = torch.ops.aten.round.default(mul_231);  mul_231 = None
    clamp_max_2 = torch.ops.aten.clamp_max.default(remainder_8, 4)
    gather_24 = torch.ops.aten.gather.default(slice_95, 1, clamp_max_2);  slice_95 = clamp_max_2 = None
    rsub_7 = torch.ops.aten.rsub.Scalar(gather_24, 1);  gather_24 = None
    add_191 = torch.ops.aten.add.Tensor(remainder_8, 1)
    mul_232 = torch.ops.aten.mul.Tensor(rsub_7, add_191);  rsub_7 = add_191 = None
    round_22 = torch.ops.aten.round.default(mul_232);  mul_232 = None
    lt_33 = torch.ops.aten.lt.Scalar(remainder_8, 5)
    mul_233 = torch.ops.aten.mul.Tensor(round_22, lt_33);  round_22 = lt_33 = None
    sub_42 = torch.ops.aten.sub.Tensor(round_21, mul_233)
    clamp_min_25 = torch.ops.aten.clamp_min.default(sub_42, 0.0);  sub_42 = None
    div_95 = torch.ops.aten.div.Tensor(clamp_min_25, 7.0);  clamp_min_25 = None
    eq_55 = torch.ops.aten.eq.Tensor(round_21, mul_233);  round_21 = mul_233 = None
    lt_34 = torch.ops.aten.lt.Scalar(remainder_8, 5);  remainder_8 = None
    bitwise_and_71 = torch.ops.aten.bitwise_and.Tensor(eq_55, lt_34);  eq_55 = lt_34 = None
    _to_copy_119 = torch.ops.aten._to_copy.default(bitwise_and_71, dtype = torch.float32);  bitwise_and_71 = None
    expand_69 = torch.ops.aten.expand.default(slice_96, [1, 24]);  slice_96 = None
    stack_17 = torch.ops.aten.stack.default([div_95, _to_copy_119, expand_69], 2);  div_95 = _to_copy_119 = expand_69 = None
    cat_61 = torch.ops.aten.cat.default([cat_60, gather_23, stack_17], 2);  cat_60 = gather_23 = stack_17 = None
    mul_234 = torch.ops.aten.mul.Tensor(where_12, 0.48)
    mul_235 = torch.ops.aten.mul.Tensor(where_12, 0.19);  where_12 = None
    add_192 = torch.ops.aten.add.Tensor(mul_234, mul_235);  mul_234 = mul_235 = None
    mul_236 = torch.ops.aten.mul.Tensor(scatter_add__1, 0.18);  scatter_add__1 = None
    add_193 = torch.ops.aten.add.Tensor(add_192, mul_236);  add_192 = mul_236 = None
    mul_237 = torch.ops.aten.mul.Tensor(scatter_add_, 0.15);  scatter_add_ = None
    add_194 = torch.ops.aten.add.Tensor(add_193, mul_237);  add_193 = mul_237 = None
    gather_25 = torch.ops.aten.gather.default(add_194, 1, getitem_59);  add_194 = None
    clamp_min_26 = torch.ops.aten.clamp_min.default(gather_25, 1e-07);  gather_25 = None
    log_9 = torch.ops.aten.log.default(clamp_min_26);  clamp_min_26 = None
    unsqueeze_187 = torch.ops.aten.unsqueeze.default(getitem_59, 2)
    expand_70 = torch.ops.aten.expand.default(unsqueeze_187, [-1, -1, 24]);  unsqueeze_187 = None
    gather_26 = torch.ops.aten.gather.default(stack_13, 1, expand_70);  stack_13 = expand_70 = None
    _param_constant209 = self._param_constant209
    t_94 = torch.ops.aten.t.default(_param_constant209);  _param_constant209 = None
    _param_constant210 = self._param_constant210
    addmm_93 = torch.ops.aten.addmm.default(_param_constant210, cat_59, t_94);  _param_constant210 = t_94 = None
    silu_57 = torch.ops.aten.silu.default(addmm_93);  addmm_93 = None
    unsqueeze_188 = torch.ops.aten.unsqueeze.default(silu_57, 1);  silu_57 = None
    expand_71 = torch.ops.aten.expand.default(unsqueeze_188, [-1, 24, -1]);  unsqueeze_188 = None
    cat_62 = torch.ops.aten.cat.default([cat_61, expand_71], 2);  expand_71 = None
    cat_63 = torch.ops.aten.cat.default([cat_62, gather_26], 2)
    view_153 = torch.ops.aten.view.default(cat_63, [24, 128]);  cat_63 = None
    _param_constant211 = self._param_constant211
    t_95 = torch.ops.aten.t.default(_param_constant211);  _param_constant211 = None
    _param_constant212 = self._param_constant212
    addmm_94 = torch.ops.aten.addmm.default(_param_constant212, view_153, t_95);  _param_constant212 = view_153 = t_95 = None
    view_154 = torch.ops.aten.view.default(addmm_94, [1, 24, 64]);  addmm_94 = None
    silu_58 = torch.ops.aten.silu.default(view_154);  view_154 = None
    view_155 = torch.ops.aten.view.default(silu_58, [24, 64]);  silu_58 = None
    _param_constant213 = self._param_constant213
    t_96 = torch.ops.aten.t.default(_param_constant213);  _param_constant213 = None
    _param_constant214 = self._param_constant214
    addmm_95 = torch.ops.aten.addmm.default(_param_constant214, view_155, t_96);  _param_constant214 = view_155 = t_96 = None
    view_156 = torch.ops.aten.view.default(addmm_95, [1, 24, 32]);  addmm_95 = None
    silu_59 = torch.ops.aten.silu.default(view_156);  view_156 = None
    view_157 = torch.ops.aten.view.default(silu_59, [24, 32])
    _param_constant215 = self._param_constant215
    t_97 = torch.ops.aten.t.default(_param_constant215);  _param_constant215 = None
    _param_constant216 = self._param_constant216
    addmm_96 = torch.ops.aten.addmm.default(_param_constant216, view_157, t_97);  _param_constant216 = view_157 = t_97 = None
    view_158 = torch.ops.aten.view.default(addmm_96, [1, 24, 6]);  addmm_96 = None
    select_107 = torch.ops.aten.select.int(gather_26, 2, 12)
    select_108 = torch.ops.aten.select.int(gather_26, 2, 11)
    select_109 = torch.ops.aten.select.int(gather_26, 2, 13)
    add_195 = torch.ops.aten.add.Tensor(select_109, select_108);  select_109 = None
    sub_43 = torch.ops.aten.sub.Tensor(select_107, select_108);  select_107 = select_108 = None
    select_110 = torch.ops.aten.select.int(view_158, 2, 3)
    sigmoid = torch.ops.aten.sigmoid.default(select_110);  select_110 = None
    mul_238 = torch.ops.aten.mul.Tensor(sub_43, sigmoid);  sub_43 = sigmoid = None
    add_196 = torch.ops.aten.add.Tensor(add_195, mul_238);  add_195 = mul_238 = None
    slice_109 = torch.ops.aten.slice.Tensor(view_158, 2, 0, 3)
    _softmax_9 = torch.ops.aten._softmax.default(slice_109, -1, False);  slice_109 = None
    unsqueeze_189 = torch.ops.aten.unsqueeze.default(add_196, 2);  add_196 = None
    slice_110 = torch.ops.aten.slice.Tensor(view_158, 2, 4, 9223372036854775807);  view_158 = None
    tanh_7 = torch.ops.aten.tanh.default(slice_110);  slice_110 = None
    cat_64 = torch.ops.aten.cat.default([_softmax_9, unsqueeze_189, tanh_7], 2);  _softmax_9 = unsqueeze_189 = tanh_7 = None
    view_159 = torch.ops.aten.view.default(cat_62, [24, 104]);  cat_62 = None
    _param_constant217 = self._param_constant217
    t_98 = torch.ops.aten.t.default(_param_constant217);  _param_constant217 = None
    _param_constant218 = self._param_constant218
    addmm_97 = torch.ops.aten.addmm.default(_param_constant218, view_159, t_98);  _param_constant218 = view_159 = t_98 = None
    view_160 = torch.ops.aten.view.default(addmm_97, [1, 24, 48]);  addmm_97 = None
    silu_60 = torch.ops.aten.silu.default(view_160);  view_160 = None
    view_161 = torch.ops.aten.view.default(silu_60, [24, 48]);  silu_60 = None
    _param_constant219 = self._param_constant219
    t_99 = torch.ops.aten.t.default(_param_constant219);  _param_constant219 = None
    _param_constant220 = self._param_constant220
    addmm_98 = torch.ops.aten.addmm.default(_param_constant220, view_161, t_99);  _param_constant220 = view_161 = t_99 = None
    view_162 = torch.ops.aten.view.default(addmm_98, [1, 24, 24]);  addmm_98 = None
    silu_61 = torch.ops.aten.silu.default(view_162);  view_162 = None
    view_163 = torch.ops.aten.view.default(silu_61, [24, 24]);  silu_61 = None
    _param_constant221 = self._param_constant221
    t_100 = torch.ops.aten.t.default(_param_constant221);  _param_constant221 = None
    _param_constant222 = self._param_constant222
    addmm_99 = torch.ops.aten.addmm.default(_param_constant222, view_163, t_100);  _param_constant222 = view_163 = t_100 = None
    view_164 = torch.ops.aten.view.default(addmm_99, [1, 24, 1]);  addmm_99 = None
    squeeze_2 = torch.ops.aten.squeeze.dim(view_164, -1);  view_164 = None
    cat_65 = torch.ops.aten.cat.default([silu_59, cat_64], 2);  silu_59 = None
    view_165 = torch.ops.aten.view.default(cat_65, [24, 38]);  cat_65 = None
    _param_constant223 = self._param_constant223
    t_101 = torch.ops.aten.t.default(_param_constant223);  _param_constant223 = None
    _param_constant224 = self._param_constant224
    addmm_100 = torch.ops.aten.addmm.default(_param_constant224, view_165, t_101);  _param_constant224 = view_165 = t_101 = None
    view_166 = torch.ops.aten.view.default(addmm_100, [1, 24, 24]);  addmm_100 = None
    silu_62 = torch.ops.aten.silu.default(view_166);  view_166 = None
    view_167 = torch.ops.aten.view.default(silu_62, [24, 24]);  silu_62 = None
    _param_constant225 = self._param_constant225
    t_102 = torch.ops.aten.t.default(_param_constant225);  _param_constant225 = None
    _param_constant226 = self._param_constant226
    addmm_101 = torch.ops.aten.addmm.default(_param_constant226, view_167, t_102);  _param_constant226 = view_167 = t_102 = None
    view_168 = torch.ops.aten.view.default(addmm_101, [1, 24, 1]);  addmm_101 = None
    squeeze_3 = torch.ops.aten.squeeze.dim(view_168, -1);  view_168 = None
    div_96 = torch.ops.aten.div.Tensor(squeeze_2, 3);  squeeze_2 = None
    tanh_8 = torch.ops.aten.tanh.default(div_96);  div_96 = None
    mul_239 = torch.ops.aten.mul.Tensor(tanh_8, 3);  tanh_8 = None
    add_197 = torch.ops.aten.add.Tensor(log_9, mul_239);  log_9 = mul_239 = None
    _tensor_constant23 = self._tensor_constant23
    mul_240 = torch.ops.aten.mul.Tensor(_tensor_constant23, 1.5);  _tensor_constant23 = None
    div_97 = torch.ops.aten.div.Tensor(squeeze_3, 1.5);  squeeze_3 = None
    tanh_9 = torch.ops.aten.tanh.default(div_97);  div_97 = None
    mul_241 = torch.ops.aten.mul.Tensor(mul_240, tanh_9);  mul_240 = tanh_9 = None
    add_198 = torch.ops.aten.add.Tensor(add_197, mul_241);  add_197 = mul_241 = None
    bitwise_not_29 = torch.ops.aten.bitwise_not.default(gather_17)
    masked_fill_16 = torch.ops.aten.masked_fill.Scalar(add_198, bitwise_not_29, -1000000000.0);  add_198 = bitwise_not_29 = None
    topk_6 = torch.ops.aten.topk.default(masked_fill_16, 6, 1)
    getitem_60 = topk_6[0];  getitem_60 = None
    getitem_61 = topk_6[1];  topk_6 = None
    gather_27 = torch.ops.aten.gather.default(getitem_59, 1, getitem_61);  getitem_59 = None
    gather_28 = torch.ops.aten.gather.default(gather_17, 1, getitem_61);  gather_17 = None
    gather_29 = torch.ops.aten.gather.default(masked_fill_16, 1, getitem_61);  masked_fill_16 = None
    unsqueeze_190 = torch.ops.aten.unsqueeze.default(mode_1, 1)
    gather_30 = torch.ops.aten.gather.default(add_187, 1, gather_27);  add_187 = None
    clamp_min_27 = torch.ops.aten.clamp_min.default(gather_30, 1e-08);  gather_30 = None
    log_10 = torch.ops.aten.log.default(clamp_min_27);  clamp_min_27 = None
    mul_242 = torch.ops.aten.mul.Tensor(log_10, 0.72);  log_10 = None
    mul_243 = torch.ops.aten.mul.Tensor(gather_29, 0.28)
    add_199 = torch.ops.aten.add.Tensor(mul_242, mul_243);  mul_242 = mul_243 = None
    where_15 = torch.ops.aten.where.self(unsqueeze_190, gather_29, add_199);  unsqueeze_190 = gather_29 = add_199 = None
    unsqueeze_191 = torch.ops.aten.unsqueeze.default(gather_27, 2);  gather_27 = None
    _to_copy_120 = torch.ops.aten._to_copy.default(unsqueeze_191, dtype = torch.float32);  unsqueeze_191 = None
    unsqueeze_192 = torch.ops.aten.unsqueeze.default(gather_28, 2);  gather_28 = None
    _to_copy_121 = torch.ops.aten._to_copy.default(unsqueeze_192, dtype = torch.float32);  unsqueeze_192 = None
    unsqueeze_193 = torch.ops.aten.unsqueeze.default(where_15, 2);  where_15 = None
    unsqueeze_194 = torch.ops.aten.unsqueeze.default(getitem_61, 2)
    expand_72 = torch.ops.aten.expand.default(unsqueeze_194, [-1, -1, 80]);  unsqueeze_194 = None
    gather_31 = torch.ops.aten.gather.default(cat_61, 1, expand_72);  cat_61 = expand_72 = None
    unsqueeze_195 = torch.ops.aten.unsqueeze.default(getitem_61, 2)
    expand_73 = torch.ops.aten.expand.default(unsqueeze_195, [-1, -1, 24]);  unsqueeze_195 = None
    gather_32 = torch.ops.aten.gather.default(gather_26, 1, expand_73);  gather_26 = expand_73 = None
    unsqueeze_196 = torch.ops.aten.unsqueeze.default(cat_59, 1);  cat_59 = None
    expand_74 = torch.ops.aten.expand.default(unsqueeze_196, [-1, 6, -1]);  unsqueeze_196 = None
    unsqueeze_197 = torch.ops.aten.unsqueeze.default(getitem_61, 2);  getitem_61 = None
    expand_75 = torch.ops.aten.expand.default(unsqueeze_197, [-1, -1, 6]);  unsqueeze_197 = None
    gather_33 = torch.ops.aten.gather.default(cat_64, 1, expand_75);  cat_64 = expand_75 = None
    _to_copy_122 = torch.ops.aten._to_copy.default(mode_1, dtype = torch.float32);  mode_1 = None
    unsqueeze_198 = torch.ops.aten.unsqueeze.default(_to_copy_122, 1);  _to_copy_122 = None
    unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, 2);  unsqueeze_198 = None
    expand_76 = torch.ops.aten.expand.default(unsqueeze_199, [-1, 6, 1]);  unsqueeze_199 = None
    cat_66 = torch.ops.aten.cat.default([_to_copy_120, _to_copy_121, unsqueeze_193, gather_31, gather_32, expand_74, gather_33, expand_76], 2);  _to_copy_120 = _to_copy_121 = unsqueeze_193 = gather_31 = gather_32 = expand_74 = gather_33 = expand_76 = None
    return cat_66
