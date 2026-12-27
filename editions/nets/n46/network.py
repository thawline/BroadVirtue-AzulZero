"""BroadVirtue. Generated single-board CPU evaluation graph. PyTorch 2.11."""
import torch
from torch import device

def forward(self, arg0_1):
    slice_1 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view = torch.ops.aten.view.default(slice_1, [1, 2, 62]);  slice_1 = None
    slice_2 = torch.ops.aten.slice.Tensor(arg0_1, 1, 25, 30)
    slice_3 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 25)
    cat = torch.ops.aten.cat.default([slice_2, slice_3], 1);  slice_2 = slice_3 = None
    mul = torch.ops.aten.mul.Tensor(cat, 5);  cat = None
    slice_4 = torch.ops.aten.slice.Tensor(arg0_1, 1, 159, 164)
    slice_5 = torch.ops.aten.slice.Tensor(view, 2, 55, 60)
    mul_1 = torch.ops.aten.mul.Tensor(slice_5, 7);  slice_5 = None
    round_1 = torch.ops.aten.round.default(mul_1);  mul_1 = None
    sum_1 = torch.ops.aten.sum.dim_IntList(round_1, [1]);  round_1 = None
    div = torch.ops.aten.div.Tensor(sum_1, 20);  sum_1 = None
    add = torch.ops.aten.add.Tensor(slice_4, div);  slice_4 = div = None
    slice_6 = torch.ops.aten.slice.Tensor(arg0_1, 1, 164, 165)
    rsub = torch.ops.aten.rsub.Scalar(slice_6, 1)
    slice_7 = torch.ops.aten.slice.Tensor(arg0_1, 1, 165, 166)
    slice_8 = torch.ops.aten.slice.Tensor(arg0_1, 1, 165, 166)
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
    new_zeros = torch.ops.aten.new_zeros.default(arg0_1, [1, 20], pin_memory = False)
    slice_15 = torch.ops.aten.slice.Tensor(arg0_1, 1, 154, 159)
    ones_like_1 = torch.ops.aten.ones_like.default(slice_6, pin_memory = False)
    new_zeros_1 = torch.ops.aten.new_zeros.default(arg0_1, [1, 2], pin_memory = False)
    view_3 = torch.ops.aten.view.default(cat_2, [1, 108]);  cat_2 = None
    new_zeros_2 = torch.ops.aten.new_zeros.default(arg0_1, [1, 108], pin_memory = False)
    cat_3 = torch.ops.aten.cat.default([mul, new_zeros, slice_15, add, slice_6, ones_like_1, new_zeros_1, view_3, new_zeros_2], 1);  mul = new_zeros = slice_15 = add = slice_6 = ones_like_1 = new_zeros_1 = view_3 = new_zeros_2 = None
    slice_16 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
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
    slice_20 = torch.ops.aten.slice.Tensor(arg0_1, 1, 168, 169)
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
    view_24 = torch.ops.aten.view.default(slice_31, [2, 25]);  slice_31 = None
    _tensor_constant5 = self._tensor_constant5
    mm_1 = torch.ops.aten.mm.default(view_24, _tensor_constant5);  view_24 = _tensor_constant5 = None
    _unsafe_view_1 = torch.ops.aten._unsafe_view.default(mm_1, [1, 2, 150]);  mm_1 = None
    view_25 = torch.ops.aten.view.default(_unsafe_view_1, [1, 2, 5, 5, 6]);  _unsafe_view_1 = None
    slice_32 = torch.ops.aten.slice.Tensor(view_23, 2, 25, 50)
    view_26 = torch.ops.aten.view.default(slice_32, [1, 2, 5, 5]);  slice_32 = None
    transpose = torch.ops.aten.transpose.int(view_26, 2, 3);  view_26 = None
    mul_14 = torch.ops.aten.mul.Tensor(transpose, 5);  transpose = None
    sum_10 = torch.ops.aten.sum.dim_IntList(mul_14, [2])
    _tensor_constant0_1 = self._tensor_constant0
    sub_3 = torch.ops.aten.sub.Tensor(_tensor_constant0_1, sum_10);  _tensor_constant0_1 = sum_10 = None
    unsqueeze_16 = torch.ops.aten.unsqueeze.default(sub_3, 2)
    eq_6 = torch.ops.aten.eq.Scalar(unsqueeze_16, 0);  unsqueeze_16 = None
    gt_5 = torch.ops.aten.gt.Scalar(mul_14, 0)
    bitwise_and_5 = torch.ops.aten.bitwise_and.Tensor(eq_6, gt_5);  eq_6 = gt_5 = None
    slice_33 = torch.ops.aten.slice.Tensor(view_25, 4, 3, 9223372036854775807)
    eq_7 = torch.ops.aten.eq.Scalar(slice_33, 4);  slice_33 = None
    _to_copy_7 = torch.ops.aten._to_copy.default(eq_7, dtype = torch.float32);  eq_7 = None
    unsqueeze_17 = torch.ops.aten.unsqueeze.default(mul_14, -1);  mul_14 = None
    unsqueeze_18 = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1)
    cat_11 = torch.ops.aten.cat.default([view_25, _to_copy_7, unsqueeze_17, unsqueeze_18], -1);  view_25 = unsqueeze_17 = unsqueeze_18 = None
    sum_11 = torch.ops.aten.sum.dim_IntList(cat_11, [2, 3])
    unsqueeze_19 = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1);  bitwise_and_5 = None
    mul_15 = torch.ops.aten.mul.Tensor(unsqueeze_19, _to_copy_7);  unsqueeze_19 = _to_copy_7 = None
    sum_12 = torch.ops.aten.sum.dim_IntList(mul_15, [2, 3]);  mul_15 = None
    div_7 = torch.ops.aten.div.Tensor(sum_11, 5);  sum_11 = None
    slice_34 = torch.ops.aten.slice.Tensor(view_23, 2, 50, 53)
    cat_12 = torch.ops.aten.cat.default([div_7, sum_12, slice_34], -1);  div_7 = sum_12 = slice_34 = None
    view_27 = torch.ops.aten.view.default(cat_12, [2, 17]);  cat_12 = None
    _param_constant70 = self._param_constant70
    t_26 = torch.ops.aten.t.default(_param_constant70);  _param_constant70 = None
    _param_constant71 = self._param_constant71
    addmm_25 = torch.ops.aten.addmm.default(_param_constant71, view_27, t_26);  _param_constant71 = view_27 = t_26 = None
    view_28 = torch.ops.aten.view.default(addmm_25, [1, 2, 32]);  addmm_25 = None
    silu_10 = torch.ops.aten.silu.default(view_28);  view_28 = None
    view_29 = torch.ops.aten.view.default(silu_10, [2, 32]);  silu_10 = None
    _param_constant72 = self._param_constant72
    t_27 = torch.ops.aten.t.default(_param_constant72);  _param_constant72 = None
    _param_constant73 = self._param_constant73
    addmm_26 = torch.ops.aten.addmm.default(_param_constant73, view_29, t_27);  _param_constant73 = view_29 = t_27 = None
    view_30 = torch.ops.aten.view.default(addmm_26, [1, 2, 1]);  addmm_26 = None
    squeeze = torch.ops.aten.squeeze.dim(view_30, -1);  view_30 = None
    view_31 = torch.ops.aten.view.default(cat_11, [50, 11]);  cat_11 = None
    _param_constant74 = self._param_constant74
    t_28 = torch.ops.aten.t.default(_param_constant74);  _param_constant74 = None
    _param_constant75 = self._param_constant75
    addmm_27 = torch.ops.aten.addmm.default(_param_constant75, view_31, t_28);  _param_constant75 = view_31 = t_28 = None
    view_32 = torch.ops.aten.view.default(addmm_27, [1, 2, 5, 5, 32]);  addmm_27 = None
    silu_11 = torch.ops.aten.silu.default(view_32);  view_32 = None
    view_33 = torch.ops.aten.view.default(silu_11, [50, 32]);  silu_11 = None
    _param_constant76 = self._param_constant76
    t_29 = torch.ops.aten.t.default(_param_constant76);  _param_constant76 = None
    _param_constant77 = self._param_constant77
    addmm_28 = torch.ops.aten.addmm.default(_param_constant77, view_33, t_29);  _param_constant77 = view_33 = t_29 = None
    view_34 = torch.ops.aten.view.default(addmm_28, [1, 2, 5, 5, 3]);  addmm_28 = None
    unbind = torch.ops.aten.unbind.int(view_34, -1);  view_34 = None
    getitem_27 = unbind[0]
    getitem_28 = unbind[1]
    getitem_29 = unbind[2];  unbind = None
    slice_35 = torch.ops.aten.slice.Tensor(cat_6, 1, 0, 50);  cat_6 = None
    view_35 = torch.ops.aten.view.default(slice_35, [1, 10, 5, 1]);  slice_35 = None
    mul_16 = torch.ops.aten.mul.Tensor(view_35, 4);  view_35 = None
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
    view_36 = torch.ops.aten.view.default(cat_13, [1, 300]);  cat_13 = None
    add_19 = torch.ops.aten.add.Tensor(add_10, view_36);  add_10 = view_36 = None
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
    slice_36 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view_37 = torch.ops.aten.view.default(slice_36, [1, 2, 62]);  slice_36 = None
    slice_37 = torch.ops.aten.slice.Tensor(view_37, 2, 0, 25)
    view_38 = torch.ops.aten.view.default(slice_37, [1, 2, 5, 5]);  slice_37 = None
    slice_38 = torch.ops.aten.slice.Tensor(view_37, 2, 25, 50)
    view_39 = torch.ops.aten.view.default(slice_38, [1, 2, 5, 5]);  slice_38 = None
    slice_39 = torch.ops.aten.slice.Tensor(view_37, 2, 50, 55)
    unsqueeze_28 = torch.ops.aten.unsqueeze.default(slice_39, 3);  slice_39 = None
    gt_6 = torch.ops.aten.gt.Scalar(unsqueeze_28, 0.999);  unsqueeze_28 = None
    mul_21 = torch.ops.aten.mul.Tensor(view_39, gt_6);  view_39 = gt_6 = None
    _tensor_constant7 = self._tensor_constant7
    expand_8 = torch.ops.aten.expand.default(_tensor_constant7, [1, 2, 5, 5]);  _tensor_constant7 = None
    gather_3 = torch.ops.aten.gather.default(mul_21, -1, expand_8);  mul_21 = expand_8 = None
    add_21 = torch.ops.aten.add.Tensor(view_38, gather_3)
    _tensor_constant8 = self._tensor_constant8
    mul_22 = torch.ops.aten.mul.Tensor(view_38, _tensor_constant8);  _tensor_constant8 = None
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
    mul_24 = torch.ops.aten.mul.Tensor(view_38, unsqueeze_30);  view_38 = unsqueeze_30 = None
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
    select_16 = torch.ops.aten.select.int(view_37, 2, 61)
    mul_27 = torch.ops.aten.mul.Tensor(select_16, 200);  select_16 = None
    select_17 = torch.ops.aten.select.int(view_37, 2, 60);  view_37 = None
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
    expand_9 = torch.ops.aten.expand.default(_tensor_constant11, [1, 2, 5, 5]);  _tensor_constant11 = None
    gather_4 = torch.ops.aten.gather.default(add_21, -1, expand_9);  add_21 = expand_9 = None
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
    slice_40 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view_40 = torch.ops.aten.view.default(slice_40, [1, 2, 62]);  slice_40 = None
    slice_41 = torch.ops.aten.slice.Tensor(view_40, 2, 25, 50)
    view_41 = torch.ops.aten.view.default(slice_41, [1, 2, 5, 5]);  slice_41 = None
    slice_42 = torch.ops.aten.slice.Tensor(view_40, 2, 50, 55)
    unsqueeze_31 = torch.ops.aten.unsqueeze.default(slice_42, 3);  slice_42 = None
    _tensor_constant12 = self._tensor_constant12
    mul_33 = torch.ops.aten.mul.Tensor(unsqueeze_31, _tensor_constant12);  unsqueeze_31 = _tensor_constant12 = None
    round_7 = torch.ops.aten.round.default(mul_33);  mul_33 = None
    _tensor_constant12_1 = self._tensor_constant12
    sub_6 = torch.ops.aten.sub.Tensor(_tensor_constant12_1, round_7);  _tensor_constant12_1 = round_7 = None
    slice_43 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 30)
    view_42 = torch.ops.aten.view.default(slice_43, [1, 6, 5]);  slice_43 = None
    mul_34 = torch.ops.aten.mul.Tensor(view_42, 20);  view_42 = None
    amax = torch.ops.aten.amax.default(mul_34, [1])
    unsqueeze_32 = torch.ops.aten.unsqueeze.default(amax, 1);  amax = None
    unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, 2);  unsqueeze_32 = None
    sum_24 = torch.ops.aten.sum.dim_IntList(mul_34, [1])
    unsqueeze_34 = torch.ops.aten.unsqueeze.default(sum_24, 1);  sum_24 = None
    unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, 2);  unsqueeze_34 = None
    sum_25 = torch.ops.aten.sum.dim_IntList(view_41, [-1], True)
    eq_12 = torch.ops.aten.eq.Scalar(sum_25, 0);  sum_25 = None
    add_31 = torch.ops.aten.add.Tensor(view_41, eq_12);  eq_12 = None
    rsub_2 = torch.ops.aten.rsub.Scalar(gather_4, 1)
    mul_35 = torch.ops.aten.mul.Tensor(add_31, rsub_2);  add_31 = rsub_2 = None
    _tensor_constant11_1 = self._tensor_constant11
    expand_10 = torch.ops.aten.expand.default(_tensor_constant11_1, [1, 2, 5, 5]);  _tensor_constant11_1 = None
    gather_5 = torch.ops.aten.gather.default(add_27, -1, expand_10);  add_27 = expand_10 = None
    unsqueeze_36 = torch.ops.aten.unsqueeze.default(sum_19, 2)
    expand_11 = torch.ops.aten.expand.default(unsqueeze_36, [1, 2, 5, 5]);  unsqueeze_36 = None
    _tensor_constant11_2 = self._tensor_constant11
    expand_12 = torch.ops.aten.expand.default(_tensor_constant11_2, [1, 2, 5, 5]);  _tensor_constant11_2 = None
    gather_6 = torch.ops.aten.gather.default(expand_11, -1, expand_12);  expand_11 = expand_12 = None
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
    expand_13 = torch.ops.aten.expand.default(unsqueeze_39, [1, 2]);  unsqueeze_39 = None
    div_8 = torch.ops.aten.div.Tensor(clamp_min, 50)
    div_9 = torch.ops.aten.div.Tensor(add_30, 20)
    add_34 = torch.ops.aten.add.Tensor(clamp_min, add_30);  add_30 = None
    div_10 = torch.ops.aten.div.Tensor(add_34, 50);  add_34 = None
    _to_copy_12 = torch.ops.aten._to_copy.default(expand_13, dtype = torch.float32);  expand_13 = None
    eq_17 = torch.ops.aten.eq.Scalar(sum_18, 4);  sum_18 = None
    sum_26 = torch.ops.aten.sum.dim_IntList(eq_17, [-1]);  eq_17 = None
    div_11 = torch.ops.aten.div.Tensor(sum_26, 5);  sum_26 = None
    eq_18 = torch.ops.aten.eq.Scalar(sum_19, 4);  sum_19 = None
    sum_27 = torch.ops.aten.sum.dim_IntList(eq_18, [-1]);  eq_18 = None
    div_12 = torch.ops.aten.div.Tensor(sum_27, 5);  sum_27 = None
    eq_19 = torch.ops.aten.eq.Scalar(sum_20, 4);  sum_20 = None
    sum_28 = torch.ops.aten.sum.dim_IntList(eq_19, [-1]);  eq_19 = None
    div_13 = torch.ops.aten.div.Tensor(sum_28, 5);  sum_28 = None
    select_18 = torch.ops.aten.select.int(view_40, 2, 61)
    mul_41 = torch.ops.aten.mul.Tensor(select_18, 200);  select_18 = None
    sub_7 = torch.ops.aten.sub.Tensor(clamp_min, mul_41);  clamp_min = mul_41 = None
    div_14 = torch.ops.aten.div.Tensor(sub_7, 14);  sub_7 = None
    select_19 = torch.ops.aten.select.int(view_40, 2, 60)
    select_20 = torch.ops.aten.select.int(view_40, 2, 61);  view_40 = None
    select_21 = torch.ops.aten.select.int(arg0_1, 1, 170)
    unsqueeze_40 = torch.ops.aten.unsqueeze.default(select_21, 1);  select_21 = None
    expand_14 = torch.ops.aten.expand.default(unsqueeze_40, [1, 2]);  unsqueeze_40 = None
    slice_44 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 30)
    sum_29 = torch.ops.aten.sum.dim_IntList(slice_44, [-1], True);  slice_44 = None
    expand_15 = torch.ops.aten.expand.default(sum_29, [1, 2]);  sum_29 = None
    stack_2 = torch.ops.aten.stack.default([div_8, div_9, div_10, _to_copy_12, div_11, div_12, div_13, div_14, select_19, select_20, expand_14, expand_15], -1);  div_8 = div_9 = div_10 = _to_copy_12 = div_11 = div_12 = div_13 = div_14 = select_19 = select_20 = expand_14 = expand_15 = None
    expand_16 = torch.ops.aten.expand.default(sub_6, [1, 2, 5, 5])
    div_15 = torch.ops.aten.div.Tensor(expand_16, 5);  expand_16 = None
    mul_42 = torch.ops.aten.mul.Tensor(mul_35, gather_5)
    div_16 = torch.ops.aten.div.Tensor(mul_42, 5);  mul_42 = None
    mul_43 = torch.ops.aten.mul.Tensor(mul_35, add_33)
    div_17 = torch.ops.aten.div.Tensor(mul_43, 10);  mul_43 = None
    mul_44 = torch.ops.aten.mul.Tensor(mul_39, gather_5);  gather_5 = None
    div_18 = torch.ops.aten.div.Tensor(mul_44, 5);  mul_44 = None
    mul_45 = torch.ops.aten.mul.Tensor(mul_39, add_33);  add_33 = None
    div_19 = torch.ops.aten.div.Tensor(mul_45, 10);  mul_45 = None
    stack_3 = torch.ops.aten.stack.default([mul_35, div_15, mul_39, mul_40, div_16, div_17, div_18, div_19, view_41, gather_4], -1);  mul_35 = div_15 = mul_39 = mul_40 = div_16 = div_17 = div_18 = div_19 = view_41 = gather_4 = None
    view_43 = torch.ops.aten.view.default(stack_3, [1, 2, 250])
    cat_14 = torch.ops.aten.cat.default([stack_2, view_43], 2);  view_43 = None
    view_44 = torch.ops.aten.view.default(cat_14, [2, 262]);  cat_14 = None
    _param_constant79 = self._param_constant79
    t_30 = torch.ops.aten.t.default(_param_constant79);  _param_constant79 = None
    _param_constant80 = self._param_constant80
    addmm_29 = torch.ops.aten.addmm.default(_param_constant80, view_44, t_30);  _param_constant80 = view_44 = t_30 = None
    view_45 = torch.ops.aten.view.default(addmm_29, [1, 2, 128]);  addmm_29 = None
    silu_12 = torch.ops.aten.silu.default(view_45);  view_45 = None
    view_46 = torch.ops.aten.view.default(silu_12, [2, 128]);  silu_12 = None
    _param_constant81 = self._param_constant81
    t_31 = torch.ops.aten.t.default(_param_constant81);  _param_constant81 = None
    _param_constant82 = self._param_constant82
    addmm_30 = torch.ops.aten.addmm.default(_param_constant82, view_46, t_31);  _param_constant82 = view_46 = t_31 = None
    view_47 = torch.ops.aten.view.default(addmm_30, [1, 2, 64]);  addmm_30 = None
    silu_13 = torch.ops.aten.silu.default(view_47);  view_47 = None
    cat_15 = torch.ops.aten.cat.default([silu_13, stack_2], 2);  silu_13 = None
    view_48 = torch.ops.aten.view.default(cat_15, [1, 152]);  cat_15 = None
    _param_constant83 = self._param_constant83
    t_32 = torch.ops.aten.t.default(_param_constant83);  _param_constant83 = None
    _param_constant84 = self._param_constant84
    addmm_31 = torch.ops.aten.addmm.default(_param_constant84, view_48, t_32);  _param_constant84 = view_48 = t_32 = None
    silu_14 = torch.ops.aten.silu.default(addmm_31);  addmm_31 = None
    _param_constant85 = self._param_constant85
    t_33 = torch.ops.aten.t.default(_param_constant85);  _param_constant85 = None
    _param_constant86 = self._param_constant86
    addmm_32 = torch.ops.aten.addmm.default(_param_constant86, silu_14, t_33);  _param_constant86 = silu_14 = t_33 = None
    select_22 = torch.ops.aten.select.int(stack_3, 1, 0)
    select_23 = torch.ops.aten.select.int(stack_3, 1, 1)
    cat_16 = torch.ops.aten.cat.default([select_22, select_23], -1);  select_22 = select_23 = None
    view_49 = torch.ops.aten.view.default(cat_16, [25, 20]);  cat_16 = None
    _param_constant87 = self._param_constant87
    t_34 = torch.ops.aten.t.default(_param_constant87);  _param_constant87 = None
    _param_constant88 = self._param_constant88
    addmm_33 = torch.ops.aten.addmm.default(_param_constant88, view_49, t_34);  _param_constant88 = view_49 = t_34 = None
    view_50 = torch.ops.aten.view.default(addmm_33, [1, 5, 5, 32]);  addmm_33 = None
    silu_15 = torch.ops.aten.silu.default(view_50);  view_50 = None
    view_51 = torch.ops.aten.view.default(silu_15, [25, 32]);  silu_15 = None
    _param_constant89 = self._param_constant89
    t_35 = torch.ops.aten.t.default(_param_constant89);  _param_constant89 = None
    _param_constant90 = self._param_constant90
    addmm_34 = torch.ops.aten.addmm.default(_param_constant90, view_51, t_35);  _param_constant90 = view_51 = t_35 = None
    view_52 = torch.ops.aten.view.default(addmm_34, [1, 5, 5, 2]);  addmm_34 = None
    transpose_2 = torch.ops.aten.transpose.int(view_52, 1, 2);  view_52 = None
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
    view_53 = torch.ops.aten.view.default(constant_pad_nd_3, [1, 180]);  constant_pad_nd_3 = None
    add_36 = torch.ops.aten.add.Tensor(index_select, view_53);  index_select = view_53 = None
    add_37 = torch.ops.aten.add.Tensor(stack_1, addmm_32);  stack_1 = addmm_32 = None
    round_8 = torch.ops.aten.round.default(mul_34)
    select_27 = torch.ops.aten.select.int(arg0_1, 1, 164)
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
    expand_17 = torch.ops.aten.expand.default(_tensor_constant13_6, [1, 6, 5]);  _tensor_constant13_6 = None
    _to_copy_22 = torch.ops.aten._to_copy.default(expand_17, dtype = torch.float32);  expand_17 = None
    expand_18 = torch.ops.aten.expand.default(mul_47, [1, 6, 5]);  mul_47 = None
    slice_58 = torch.ops.aten.slice.Tensor(round_8, 1, 5, 6)
    expand_19 = torch.ops.aten.expand.default(slice_58, [1, 6, 5]);  slice_58 = None
    div_21 = torch.ops.aten.div.Tensor(expand_19, 5);  expand_19 = None
    sum_30 = torch.ops.aten.sum.dim_IntList(round_8, [1], True)
    expand_20 = torch.ops.aten.expand.default(sum_30, [1, 6, 5]);  sum_30 = None
    div_22 = torch.ops.aten.div.Tensor(expand_20, 10);  expand_20 = None
    amax_7 = torch.ops.aten.amax.default(round_8, [1], True);  round_8 = None
    expand_21 = torch.ops.aten.expand.default(amax_7, [1, 6, 5]);  amax_7 = None
    div_23 = torch.ops.aten.div.Tensor(expand_21, 5);  expand_21 = None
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
    expand_22 = torch.ops.aten.expand.default(unsqueeze_84, [1, 6, 5]);  unsqueeze_84 = None
    select_52 = torch.ops.aten.select.int(arg0_1, 1, 170)
    unsqueeze_85 = torch.ops.aten.unsqueeze.default(select_52, 1);  select_52 = None
    unsqueeze_86 = torch.ops.aten.unsqueeze.default(unsqueeze_85, 2);  unsqueeze_85 = None
    expand_23 = torch.ops.aten.expand.default(unsqueeze_86, [1, 6, 5]);  unsqueeze_86 = None
    select_53 = torch.ops.aten.select.int(round_9, 1, 0)
    unsqueeze_87 = torch.ops.aten.unsqueeze.default(select_53, 1);  select_53 = None
    unsqueeze_88 = torch.ops.aten.unsqueeze.default(unsqueeze_87, 2);  unsqueeze_87 = None
    expand_24 = torch.ops.aten.expand.default(unsqueeze_88, [1, 6, 5]);  unsqueeze_88 = None
    div_35 = torch.ops.aten.div.Tensor(expand_24, 7);  expand_24 = None
    select_54 = torch.ops.aten.select.int(round_9, 1, 1);  round_9 = None
    unsqueeze_89 = torch.ops.aten.unsqueeze.default(select_54, 1);  select_54 = None
    unsqueeze_90 = torch.ops.aten.unsqueeze.default(unsqueeze_89, 2);  unsqueeze_89 = None
    expand_25 = torch.ops.aten.expand.default(unsqueeze_90, [1, 6, 5]);  unsqueeze_90 = None
    div_36 = torch.ops.aten.div.Tensor(expand_25, 7);  expand_25 = None
    stack_4 = torch.ops.aten.stack.default([div_20, _to_copy_22, expand_18, div_21, div_22, div_23, div_24, div_25, div_26, div_27, div_28, div_29, div_30, div_31, div_32, div_33, div_34, expand_22, expand_23, div_35, div_36], -1);  div_20 = _to_copy_22 = expand_18 = div_21 = div_22 = div_23 = div_24 = div_25 = div_26 = div_27 = div_28 = div_29 = div_30 = div_31 = div_32 = div_33 = div_34 = expand_22 = expand_23 = div_35 = div_36 = None
    div_37 = torch.ops.aten.div.Tensor(mul_55, 7);  mul_55 = None
    div_38 = torch.ops.aten.div.Tensor(mul_52, 10);  mul_52 = None
    div_39 = torch.ops.aten.div.Tensor(sub_9, 14);  sub_9 = None
    _to_copy_24 = torch.ops.aten._to_copy.default(bitwise_and_7, dtype = torch.float32);  bitwise_and_7 = None
    _to_copy_25 = torch.ops.aten._to_copy.default(bitwise_and_9, dtype = torch.float32);  bitwise_and_9 = None
    cat_26 = torch.ops.aten.cat.default([stack_4, div_37, div_38, div_39, _to_copy_24, _to_copy_25], -1);  stack_4 = div_37 = div_38 = div_39 = _to_copy_24 = _to_copy_25 = None
    view_54 = torch.ops.aten.view.default(cat_26, [30, 47])
    _param_constant91 = self._param_constant91
    t_36 = torch.ops.aten.t.default(_param_constant91);  _param_constant91 = None
    _param_constant92 = self._param_constant92
    addmm_35 = torch.ops.aten.addmm.default(_param_constant92, view_54, t_36);  _param_constant92 = view_54 = t_36 = None
    view_55 = torch.ops.aten.view.default(addmm_35, [1, 6, 5, 48]);  addmm_35 = None
    silu_16 = torch.ops.aten.silu.default(view_55);  view_55 = None
    view_56 = torch.ops.aten.view.default(silu_16, [30, 48]);  silu_16 = None
    _param_constant93 = self._param_constant93
    t_37 = torch.ops.aten.t.default(_param_constant93);  _param_constant93 = None
    _param_constant94 = self._param_constant94
    addmm_36 = torch.ops.aten.addmm.default(_param_constant94, view_56, t_37);  _param_constant94 = view_56 = t_37 = None
    view_57 = torch.ops.aten.view.default(addmm_36, [1, 6, 5, 32]);  addmm_36 = None
    silu_17 = torch.ops.aten.silu.default(view_57);  view_57 = None
    gt_16 = torch.ops.aten.gt.Scalar(mul_34, 0)
    unsqueeze_91 = torch.ops.aten.unsqueeze.default(gt_16, -1);  gt_16 = None
    mul_72 = torch.ops.aten.mul.Tensor(silu_17, unsqueeze_91);  silu_17 = unsqueeze_91 = None
    view_58 = torch.ops.aten.view.default(mul_72, [30, 32])
    _param_constant95 = self._param_constant95
    t_38 = torch.ops.aten.t.default(_param_constant95);  _param_constant95 = None
    _param_constant96 = self._param_constant96
    addmm_37 = torch.ops.aten.addmm.default(_param_constant96, view_58, t_38);  _param_constant96 = view_58 = t_38 = None
    view_59 = torch.ops.aten.view.default(addmm_37, [1, 6, 5, 6]);  addmm_37 = None
    view_60 = torch.ops.aten.view.default(view_59, [1, 180]);  view_59 = None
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
    add_48 = torch.ops.aten.add.Tensor(add_36, view_60);  add_36 = view_60 = None
    add_49 = torch.ops.aten.add.Tensor(add_37, addmm_39);  add_37 = addmm_39 = None
    slice_60 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view_61 = torch.ops.aten.view.default(slice_60, [-1, 2, 62]);  slice_60 = None
    slice_61 = torch.ops.aten.slice.Tensor(view_61, 2, 0, 25)
    view_62 = torch.ops.aten.view.default(slice_61, [1, 2, 5, 5]);  slice_61 = None
    gt_17 = torch.ops.aten.gt.Scalar(view_62, 0.5);  view_62 = None
    slice_62 = torch.ops.aten.slice.Tensor(view_61, 2, 25, 50)
    view_63 = torch.ops.aten.view.default(slice_62, [1, 2, 5, 5]);  slice_62 = None
    gt_18 = torch.ops.aten.gt.Scalar(view_63, 0.5);  view_63 = None
    slice_63 = torch.ops.aten.slice.Tensor(view_61, 2, 50, 55)
    ge_7 = torch.ops.aten.ge.Scalar(slice_63, 0.999);  slice_63 = None
    bitwise_not_15 = torch.ops.aten.bitwise_not.default(gt_17)
    sum_37 = torch.ops.aten.sum.dim_IntList(bitwise_not_15, [-1]);  bitwise_not_15 = None
    _tensor_constant1_2 = self._tensor_constant1
    expand_26 = torch.ops.aten.expand.default(_tensor_constant1_2, [1, 2, -1, -1]);  _tensor_constant1_2 = None
    gather_7 = torch.ops.aten.gather.default(gt_17, -1, expand_26);  expand_26 = None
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
    expand_27 = torch.ops.aten.expand.default(_tensor_constant2_1, [1, 2, -1, -1]);  _tensor_constant2_1 = None
    gather_8 = torch.ops.aten.gather.default(bitwise_and_15, -1, expand_27);  bitwise_and_15 = expand_27 = None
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
    expand_28 = torch.ops.aten.expand.default(_tensor_constant1_3, [1, 2, -1, -1]);  _tensor_constant1_3 = None
    gather_9 = torch.ops.aten.gather.default(bitwise_or_3, -1, expand_28);  bitwise_or_3 = expand_28 = None
    all_4 = torch.ops.aten.all.dim(gather_9, -2);  gather_9 = None
    sum_41 = torch.ops.aten.sum.dim_IntList(all_4, [-1]);  all_4 = None
    mul_75 = torch.ops.aten.mul.Tensor(sum_41, 10);  sum_41 = None
    add_51 = torch.ops.aten.add.Tensor(add_50, mul_75);  add_50 = mul_75 = None
    select_56 = torch.ops.aten.select.int(view_61, 2, 60);  view_61 = None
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
    view_64 = torch.ops.aten.view.default(cat_28, [1, 44]);  cat_28 = None
    unsqueeze_95 = torch.ops.aten.unsqueeze.default(any_9, 1);  any_9 = None
    _to_copy_32 = torch.ops.aten._to_copy.default(unsqueeze_95, dtype = torch.float32);  unsqueeze_95 = None
    cat_29 = torch.ops.aten.cat.default([view_64, _to_copy_32], -1);  view_64 = _to_copy_32 = None
    slice_64 = torch.ops.aten.slice.Tensor(arg0_1, 1, 25, 9223372036854775807)
    cat_30 = torch.ops.aten.cat.default([slice_64, cat_29], 1);  slice_64 = cat_29 = None
    _param_constant101 = self._param_constant101
    t_41 = torch.ops.aten.t.default(_param_constant101);  _param_constant101 = None
    _param_constant102 = self._param_constant102
    addmm_40 = torch.ops.aten.addmm.default(_param_constant102, cat_30, t_41);  _param_constant102 = cat_30 = t_41 = None
    slice_65 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 25)
    mul_77 = torch.ops.aten.mul.Tensor(slice_65, 20);  slice_65 = None
    round_11 = torch.ops.aten.round.default(mul_77);  mul_77 = None
    view_65 = torch.ops.aten.view.default(round_11, [-1, 5, 5]);  round_11 = None
    _tensor_constant16 = self._tensor_constant16
    mul_78 = torch.ops.aten.mul.Tensor(view_65, _tensor_constant16);  view_65 = _tensor_constant16 = None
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
    slice_66 = torch.ops.aten.slice.Tensor(arg0_1, 1, 168, 169)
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
    slice_69 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 25)
    mul_82 = torch.ops.aten.mul.Tensor(slice_69, 20);  slice_69 = None
    round_12 = torch.ops.aten.round.default(mul_82);  mul_82 = None
    view_66 = torch.ops.aten.view.default(round_12, [-1, 5, 5]);  round_12 = None
    _tensor_constant16_1 = self._tensor_constant16
    mul_83 = torch.ops.aten.mul.Tensor(view_66, _tensor_constant16_1);  view_66 = _tensor_constant16_1 = None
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
    view_67 = torch.ops.aten.view.default(silu_26, [5, 128]);  silu_26 = None
    _param_constant131 = self._param_constant131
    t_55 = torch.ops.aten.t.default(_param_constant131);  _param_constant131 = None
    _param_constant132 = self._param_constant132
    addmm_54 = torch.ops.aten.addmm.default(_param_constant132, view_67, t_55);  _param_constant132 = view_67 = t_55 = None
    view_68 = torch.ops.aten.view.default(addmm_54, [1, 5, 30]);  addmm_54 = None
    _param_constant133 = self._param_constant133
    t_56 = torch.ops.aten.t.default(_param_constant133);  _param_constant133 = None
    _param_constant134 = self._param_constant134
    addmm_55 = torch.ops.aten.addmm.default(_param_constant134, getitem_42, t_56);  _param_constant134 = t_56 = None
    unsqueeze_97 = torch.ops.aten.unsqueeze.default(addmm_55, 1);  addmm_55 = None
    add_60 = torch.ops.aten.add.Tensor(view_68, unsqueeze_97);  view_68 = unsqueeze_97 = None
    view_69 = torch.ops.aten.view.default(add_60, [1, 150]);  add_60 = None
    _param_constant135 = self._param_constant135
    t_57 = torch.ops.aten.t.default(_param_constant135);  _param_constant135 = None
    _param_constant136 = self._param_constant136
    addmm_56 = torch.ops.aten.addmm.default(_param_constant136, getitem_42, t_57);  _param_constant136 = t_57 = None
    cat_32 = torch.ops.aten.cat.default([view_69, addmm_56], 1);  view_69 = addmm_56 = None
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
    view_70 = torch.ops.aten.view.default(bitwise_and_17, [1, 180]);  bitwise_and_17 = None
    bitwise_not_19 = torch.ops.aten.bitwise_not.default(view_70)
    masked_fill_9 = torch.ops.aten.masked_fill.Scalar(add_61, bitwise_not_19, -1000000000.0);  bitwise_not_19 = None
    _softmax_2 = torch.ops.aten._softmax.default(masked_fill_9, 1, False)
    mul_85 = torch.ops.aten.mul.Tensor(_softmax_2, view_70);  _softmax_2 = None
    _log_softmax = torch.ops.aten._log_softmax.default(masked_fill_9, 1, False);  masked_fill_9 = None
    amax_12 = torch.ops.aten.amax.default(mul_85, [1])
    mul_86 = torch.ops.aten.mul.Tensor(mul_85, _log_softmax)
    sum_44 = torch.ops.aten.sum.dim_IntList(mul_86, [1]);  mul_86 = None
    neg_8 = torch.ops.aten.neg.default(sum_44);  sum_44 = None
    div_46 = torch.ops.aten.div.Tensor(neg_8, 4);  neg_8 = None
    _to_copy_35 = torch.ops.aten._to_copy.default(view_70, dtype = torch.float32)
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
    _to_copy_36 = torch.ops.aten._to_copy.default(view_70, dtype = torch.float32)
    view_71 = torch.ops.aten.view.default(div_48, [1, 6, 5, 6]);  div_48 = None
    view_72 = torch.ops.aten.view.default(mul_85, [1, 6, 5, 6])
    view_73 = torch.ops.aten.view.default(_to_copy_36, [1, 6, 5, 6]);  _to_copy_36 = None
    cat_34 = torch.ops.aten.cat.default([view_71, view_72, view_73], 3);  view_71 = view_72 = view_73 = None
    cat_35 = torch.ops.aten.cat.default([cat_26, cat_34], 3);  cat_34 = None
    view_74 = torch.ops.aten.view.default(cat_35, [30, 65]);  cat_35 = None
    _param_constant137 = self._param_constant137
    t_58 = torch.ops.aten.t.default(_param_constant137);  _param_constant137 = None
    _param_constant138 = self._param_constant138
    addmm_57 = torch.ops.aten.addmm.default(_param_constant138, view_74, t_58);  _param_constant138 = view_74 = t_58 = None
    view_75 = torch.ops.aten.view.default(addmm_57, [1, 6, 5, 64]);  addmm_57 = None
    silu_27 = torch.ops.aten.silu.default(view_75);  view_75 = None
    view_76 = torch.ops.aten.view.default(silu_27, [30, 64]);  silu_27 = None
    _param_constant139 = self._param_constant139
    t_59 = torch.ops.aten.t.default(_param_constant139);  _param_constant139 = None
    _param_constant140 = self._param_constant140
    addmm_58 = torch.ops.aten.addmm.default(_param_constant140, view_76, t_59);  _param_constant140 = view_76 = t_59 = None
    view_77 = torch.ops.aten.view.default(addmm_58, [1, 6, 5, 32]);  addmm_58 = None
    silu_28 = torch.ops.aten.silu.default(view_77);  view_77 = None
    view_78 = torch.ops.aten.view.default(view_70, [1, 6, 5, 6])
    any_10 = torch.ops.aten.any.dim(view_78, -1, True);  view_78 = None
    mul_87 = torch.ops.aten.mul.Tensor(silu_28, any_10)
    sum_46 = torch.ops.aten.sum.dim_IntList(mul_87, [1, 2]);  mul_87 = None
    sum_47 = torch.ops.aten.sum.dim_IntList(any_10, [1, 2])
    clamp_min_7 = torch.ops.aten.clamp_min.default(sum_47, 1);  sum_47 = None
    div_49 = torch.ops.aten.div.Tensor(sum_46, clamp_min_7);  sum_46 = clamp_min_7 = None
    view_79 = torch.ops.aten.view.default(mul_85, [1, 6, 5, 6]);  mul_85 = None
    sum_48 = torch.ops.aten.sum.dim_IntList(view_79, [-1], True);  view_79 = None
    mul_88 = torch.ops.aten.mul.Tensor(silu_28, sum_48);  sum_48 = None
    sum_49 = torch.ops.aten.sum.dim_IntList(mul_88, [1, 2]);  mul_88 = None
    mul_89 = torch.ops.aten.mul.Tensor(silu_28, any_10);  silu_28 = any_10 = None
    amax_13 = torch.ops.aten.amax.default(mul_89, [1, 2]);  mul_89 = None
    cat_36 = torch.ops.aten.cat.default([div_49, sum_49, amax_13], 1);  div_49 = sum_49 = amax_13 = None
    view_80 = torch.ops.aten.view.default(stack_2, [1, 24])
    cat_37 = torch.ops.aten.cat.default([getitem_42, view_80, stack_5, cat_36], 1);  view_80 = stack_5 = cat_36 = None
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
    any_11 = torch.ops.aten.any.dim(view_70, 1, True)
    mul_92 = torch.ops.aten.mul.Tensor(mul_91, any_11);  mul_91 = any_11 = None
    mul_93 = torch.ops.aten.mul.Tensor(mul_92, 0.5);  mul_92 = None
    add_62 = torch.ops.aten.add.Tensor(log, mul_93);  log = mul_93 = None
    view_81 = torch.ops.aten.view.default(view_70, [1, 30, 6])
    any_12 = torch.ops.aten.any.dim(view_81, -1);  view_81 = None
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
    _unsafe_view_2 = torch.ops.aten._unsafe_view.default(clone, [1, 5, 100]);  clone = None
    remainder = torch.ops.aten.remainder.Scalar(getitem_49, 5)
    unsqueeze_100 = torch.ops.aten.unsqueeze.default(remainder, -1);  remainder = None
    expand_29 = torch.ops.aten.expand.default(unsqueeze_100, [-1, -1, 100]);  unsqueeze_100 = None
    gather_10 = torch.ops.aten.gather.default(_unsafe_view_2, 1, expand_29);  _unsafe_view_2 = expand_29 = None
    view_82 = torch.ops.aten.view.default(cat_26, [1, 30, 47])
    unsqueeze_101 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_30 = torch.ops.aten.expand.default(unsqueeze_101, [-1, -1, 47]);  unsqueeze_101 = None
    gather_11 = torch.ops.aten.gather.default(view_82, 1, expand_30);  view_82 = expand_30 = None
    view_83 = torch.ops.aten.view.default(view_70, [1, 30, 6])
    unsqueeze_102 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_31 = torch.ops.aten.expand.default(unsqueeze_102, [-1, -1, 6]);  unsqueeze_102 = None
    gather_12 = torch.ops.aten.gather.default(view_83, 1, expand_31);  view_83 = expand_31 = None
    view_84 = torch.ops.aten.view.default(add_61, [1, 30, 6])
    unsqueeze_103 = torch.ops.aten.unsqueeze.default(getitem_49, -1)
    expand_32 = torch.ops.aten.expand.default(unsqueeze_103, [-1, -1, 6]);  unsqueeze_103 = None
    gather_13 = torch.ops.aten.gather.default(view_84, 1, expand_32);  view_84 = expand_32 = None
    bitwise_not_20 = torch.ops.aten.bitwise_not.default(gather_12)
    masked_fill_10 = torch.ops.aten.masked_fill.Scalar(gather_13, bitwise_not_20, -1000000000.0);  gather_13 = bitwise_not_20 = None
    view_85 = torch.ops.aten.view.default(masked_fill_10, [1, 18]);  masked_fill_10 = None
    _log_softmax_1 = torch.ops.aten._log_softmax.default(view_85, 1, False);  view_85 = None
    view_86 = torch.ops.aten.view.default(_log_softmax_1, [1, 3, 6]);  _log_softmax_1 = None
    exp_2 = torch.ops.aten.exp.default(view_86)
    mul_94 = torch.ops.aten.mul.Tensor(exp_2, gather_12);  exp_2 = None
    _to_copy_38 = torch.ops.aten._to_copy.default(gather_12, dtype = torch.float32)
    clamp_6 = torch.ops.aten.clamp.default(view_86, -10.0, 0.0)
    div_51 = torch.ops.aten.div.Tensor(clamp_6, 5.0);  clamp_6 = None
    cat_38 = torch.ops.aten.cat.default([gather_11, gather_10, _to_copy_38, mul_94, div_51], -1);  gather_11 = gather_10 = _to_copy_38 = div_51 = None
    view_87 = torch.ops.aten.view.default(stack_2, [1, 24])
    _softmax_3 = torch.ops.aten._softmax.default(add_62, 1, False)
    _to_copy_39 = torch.ops.aten._to_copy.default(sum_50, dtype = torch.float32);  sum_50 = None
    div_52 = torch.ops.aten.div.Tensor(_to_copy_39, 3.0);  _to_copy_39 = None
    amax_14 = torch.ops.aten.amax.default(mul_94, [1, 2])
    unsqueeze_104 = torch.ops.aten.unsqueeze.default(amax_14, 1);  amax_14 = None
    mul_95 = torch.ops.aten.mul.Tensor(mul_94, view_86);  view_86 = None
    sum_51 = torch.ops.aten.sum.dim_IntList(mul_95, [1, 2]);  mul_95 = None
    unsqueeze_105 = torch.ops.aten.unsqueeze.default(sum_51, 1);  sum_51 = None
    neg_9 = torch.ops.aten.neg.default(unsqueeze_105);  unsqueeze_105 = None
    div_53 = torch.ops.aten.div.Tensor(neg_9, 3);  neg_9 = None
    cat_39 = torch.ops.aten.cat.default([getitem_42, view_87, _softmax_3, div_52, unsqueeze_104, div_53], -1);  view_87 = _softmax_3 = div_52 = unsqueeze_104 = div_53 = None
    any_13 = torch.ops.aten.any.dim(gather_12, 2, True)
    view_88 = torch.ops.aten.view.default(cat_38, [3, 165])
    _param_constant147 = self._param_constant147
    t_63 = torch.ops.aten.t.default(_param_constant147);  _param_constant147 = None
    _param_constant148 = self._param_constant148
    addmm_62 = torch.ops.aten.addmm.default(_param_constant148, view_88, t_63);  _param_constant148 = view_88 = t_63 = None
    view_89 = torch.ops.aten.view.default(addmm_62, [1, 3, 112]);  addmm_62 = None
    silu_31 = torch.ops.aten.silu.default(view_89);  view_89 = None
    view_90 = torch.ops.aten.view.default(silu_31, [3, 112]);  silu_31 = None
    _param_constant149 = self._param_constant149
    t_64 = torch.ops.aten.t.default(_param_constant149);  _param_constant149 = None
    _param_constant150 = self._param_constant150
    addmm_63 = torch.ops.aten.addmm.default(_param_constant150, view_90, t_64);  _param_constant150 = view_90 = t_64 = None
    view_91 = torch.ops.aten.view.default(addmm_63, [1, 3, 64]);  addmm_63 = None
    silu_32 = torch.ops.aten.silu.default(view_91);  view_91 = None
    mul_96 = torch.ops.aten.mul.Tensor(silu_32, any_13);  silu_32 = any_13 = None
    _param_constant151 = self._param_constant151
    t_65 = torch.ops.aten.t.default(_param_constant151);  _param_constant151 = None
    _param_constant152 = self._param_constant152
    addmm_64 = torch.ops.aten.addmm.default(_param_constant152, cat_39, t_65);  _param_constant152 = t_65 = None
    silu_33 = torch.ops.aten.silu.default(addmm_64);  addmm_64 = None
    _param_constant153 = self._param_constant153
    t_66 = torch.ops.aten.t.default(_param_constant153);  _param_constant153 = None
    _param_constant154 = self._param_constant154
    addmm_65 = torch.ops.aten.addmm.default(_param_constant154, silu_33, t_66);  _param_constant154 = silu_33 = t_66 = None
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
    expand_33 = torch.ops.aten.expand.default(unsqueeze_106, [-1, 3, -1]);  unsqueeze_106 = None
    cat_41 = torch.ops.aten.cat.default([mul_96, expand_33], 2);  mul_96 = expand_33 = None
    view_92 = torch.ops.aten.view.default(cat_41, [3, 128]);  cat_41 = None
    _param_constant159 = self._param_constant159
    t_69 = torch.ops.aten.t.default(_param_constant159);  _param_constant159 = None
    _param_constant160 = self._param_constant160
    addmm_68 = torch.ops.aten.addmm.default(_param_constant160, view_92, t_69);  _param_constant160 = view_92 = t_69 = None
    view_93 = torch.ops.aten.view.default(addmm_68, [1, 3, 64]);  addmm_68 = None
    silu_37 = torch.ops.aten.silu.default(view_93);  view_93 = None
    view_94 = torch.ops.aten.view.default(silu_37, [3, 64]);  silu_37 = None
    _param_constant161 = self._param_constant161
    t_70 = torch.ops.aten.t.default(_param_constant161);  _param_constant161 = None
    _param_constant162 = self._param_constant162
    addmm_69 = torch.ops.aten.addmm.default(_param_constant162, view_94, t_70);  _param_constant162 = view_94 = t_70 = None
    view_95 = torch.ops.aten.view.default(addmm_69, [1, 3, 6]);  addmm_69 = None
    select_61 = torch.ops.aten.select.int(add_62, 1, 0)
    select_62 = torch.ops.aten.select.int(add_62, 1, 2)
    sub_18 = torch.ops.aten.sub.Tensor(select_61, select_62);  select_61 = select_62 = None
    unsqueeze_107 = torch.ops.aten.unsqueeze.default(sub_18, 1);  sub_18 = None
    unsqueeze_108 = torch.ops.aten.unsqueeze.default(unsqueeze_107, 2);  unsqueeze_107 = None
    mul_98 = torch.ops.aten.mul.Tensor(unsqueeze_108, 0.5);  unsqueeze_108 = None
    add_63 = torch.ops.aten.add.Tensor(mul_98, view_95);  mul_98 = view_95 = None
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
    slice_72 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 30)
    view_96 = torch.ops.aten.view.default(slice_72, [-1, 6, 5]);  slice_72 = None
    gt_24 = torch.ops.aten.gt.Scalar(view_96, 0)
    _to_copy_40 = torch.ops.aten._to_copy.default(gt_24, dtype = torch.float32);  gt_24 = None
    sum_58 = torch.ops.aten.sum.dim_IntList(_to_copy_40, [1, 2]);  _to_copy_40 = None
    sum_59 = torch.ops.aten.sum.dim_IntList(view_96, [1])
    mul_105 = torch.ops.aten.mul.Tensor(sum_59, 4);  sum_59 = None
    amax_17 = torch.ops.aten.amax.default(view_96, [1])
    mul_106 = torch.ops.aten.mul.Tensor(amax_17, 4);  amax_17 = None
    select_63 = torch.ops.aten.select.int(view_96, 1, 5)
    mul_107 = torch.ops.aten.mul.Tensor(select_63, 4);  select_63 = None
    slice_73 = torch.ops.aten.slice.Tensor(arg0_1, 1, 154, 159)
    slice_74 = torch.ops.aten.slice.Tensor(arg0_1, 1, 159, 164)
    gt_25 = torch.ops.aten.gt.Scalar(view_96, 0);  view_96 = None
    _to_copy_41 = torch.ops.aten._to_copy.default(gt_25, dtype = torch.float32);  gt_25 = None
    sum_60 = torch.ops.aten.sum.dim_IntList(_to_copy_41, [1]);  _to_copy_41 = None
    div_56 = torch.ops.aten.div.Tensor(sum_60, 6.0);  sum_60 = None
    stack_7 = torch.ops.aten.stack.default([mul_105, mul_106, mul_107, slice_73, slice_74, div_56], 2);  mul_105 = mul_106 = mul_107 = slice_73 = slice_74 = div_56 = None
    bitwise_not_22 = torch.ops.aten.bitwise_not.default(view_70)
    masked_fill_12 = torch.ops.aten.masked_fill.Scalar(add_61, bitwise_not_22, -1000000000.0);  bitwise_not_22 = None
    _softmax_4 = torch.ops.aten._softmax.default(masked_fill_12, 1, False);  masked_fill_12 = None
    mul_108 = torch.ops.aten.mul.Tensor(_softmax_4, view_70);  _softmax_4 = None
    view_97 = torch.ops.aten.view.default(mul_108, [1, 6, 5, 6])
    slice_75 = torch.ops.aten.slice.Tensor(view_97, 3, 0, 5)
    sum_61 = torch.ops.aten.sum.dim_IntList(slice_75, [1]);  slice_75 = None
    transpose_14 = torch.ops.aten.transpose.int(sum_61, 1, 2);  sum_61 = None
    amax_18 = torch.ops.aten.amax.default(mul_108, [1])
    clamp_min_9 = torch.ops.aten.clamp_min.default(mul_108, 1e-09)
    log_1 = torch.ops.aten.log.default(clamp_min_9);  clamp_min_9 = None
    mul_109 = torch.ops.aten.mul.Tensor(mul_108, log_1);  mul_108 = log_1 = None
    sum_62 = torch.ops.aten.sum.dim_IntList(mul_109, [1]);  mul_109 = None
    neg_10 = torch.ops.aten.neg.default(sum_62);  sum_62 = None
    div_57 = torch.ops.aten.div.Tensor(neg_10, 4);  neg_10 = None
    _to_copy_42 = torch.ops.aten._to_copy.default(view_70, dtype = torch.float32)
    sum_63 = torch.ops.aten.sum.dim_IntList(_to_copy_42, [1]);  _to_copy_42 = None
    div_58 = torch.ops.aten.div.Tensor(sum_63, 50);  sum_63 = None
    div_59 = torch.ops.aten.div.Tensor(sum_58, 12.0)
    select_64 = torch.ops.aten.select.int(view_97, 1, 5)
    sum_64 = torch.ops.aten.sum.dim_IntList(select_64, [1, 2]);  select_64 = None
    select_65 = torch.ops.aten.select.int(view_97, 3, 5);  view_97 = None
    sum_65 = torch.ops.aten.sum.dim_IntList(select_65, [1, 2]);  select_65 = None
    select_66 = torch.ops.aten.select.int(arg0_1, 1, 164)
    select_67 = torch.ops.aten.select.int(arg0_1, 1, 165)
    select_68 = torch.ops.aten.select.int(arg0_1, 1, 170)
    select_69 = torch.ops.aten.select.int(arg0_1, 1, 171)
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
    view_98 = torch.ops.aten.view.default(cat_44, [1, 2, 5, 60]);  cat_44 = None
    _tensor_constant20 = self._tensor_constant20
    expand_34 = torch.ops.aten.expand.default(_tensor_constant20, [1, 2, 5, 5]);  _tensor_constant20 = None
    cat_45 = torch.ops.aten.cat.default([view_98, expand_34], 3);  view_98 = expand_34 = None
    transpose_15 = torch.ops.aten.transpose.int(stack_3, 2, 3)
    clone_1 = torch.ops.aten.clone.default(transpose_15, memory_format = torch.contiguous_format);  transpose_15 = None
    _unsafe_view_3 = torch.ops.aten._unsafe_view.default(clone_1, [1, 2, 5, 50]);  clone_1 = None
    unsqueeze_110 = torch.ops.aten.unsqueeze.default(stack_7, 1);  stack_7 = None
    expand_35 = torch.ops.aten.expand.default(unsqueeze_110, [1, 2, 5, 6]);  unsqueeze_110 = None
    cat_46 = torch.ops.aten.cat.default([_unsafe_view_3, expand_35], 3);  _unsafe_view_3 = expand_35 = None
    view_99 = torch.ops.aten.view.default(cat_45, [10, 65]);  cat_45 = None
    _param_constant167 = self._param_constant167
    t_73 = torch.ops.aten.t.default(_param_constant167);  _param_constant167 = None
    _param_constant168 = self._param_constant168
    addmm_72 = torch.ops.aten.addmm.default(_param_constant168, view_99, t_73);  _param_constant168 = view_99 = t_73 = None
    view_100 = torch.ops.aten.view.default(addmm_72, [1, 2, 5, 48]);  addmm_72 = None
    silu_39 = torch.ops.aten.silu.default(view_100);  view_100 = None
    view_101 = torch.ops.aten.view.default(silu_39, [10, 48]);  silu_39 = None
    _param_constant169 = self._param_constant169
    t_74 = torch.ops.aten.t.default(_param_constant169);  _param_constant169 = None
    _param_constant170 = self._param_constant170
    addmm_73 = torch.ops.aten.addmm.default(_param_constant170, view_101, t_74);  _param_constant170 = view_101 = t_74 = None
    view_102 = torch.ops.aten.view.default(addmm_73, [1, 2, 5, 20]);  addmm_73 = None
    silu_40 = torch.ops.aten.silu.default(view_102);  view_102 = None
    view_103 = torch.ops.aten.view.default(silu_40, [1, 2, 100]);  silu_40 = None
    view_104 = torch.ops.aten.view.default(cat_46, [10, 56]);  cat_46 = None
    _param_constant171 = self._param_constant171
    t_75 = torch.ops.aten.t.default(_param_constant171);  _param_constant171 = None
    _param_constant172 = self._param_constant172
    addmm_74 = torch.ops.aten.addmm.default(_param_constant172, view_104, t_75);  _param_constant172 = view_104 = t_75 = None
    view_105 = torch.ops.aten.view.default(addmm_74, [1, 2, 5, 40]);  addmm_74 = None
    silu_41 = torch.ops.aten.silu.default(view_105);  view_105 = None
    view_106 = torch.ops.aten.view.default(silu_41, [10, 40]);  silu_41 = None
    _param_constant173 = self._param_constant173
    t_76 = torch.ops.aten.t.default(_param_constant173);  _param_constant173 = None
    _param_constant174 = self._param_constant174
    addmm_75 = torch.ops.aten.addmm.default(_param_constant174, view_106, t_76);  _param_constant174 = view_106 = t_76 = None
    view_107 = torch.ops.aten.view.default(addmm_75, [1, 2, 5, 16]);  addmm_75 = None
    silu_42 = torch.ops.aten.silu.default(view_107);  view_107 = None
    view_108 = torch.ops.aten.view.default(silu_42, [1, 2, 80]);  silu_42 = None
    cat_47 = torch.ops.aten.cat.default([stack_2, view_103, view_108], 2);  view_103 = view_108 = None
    view_109 = torch.ops.aten.view.default(cat_47, [2, 192]);  cat_47 = None
    _param_constant175 = self._param_constant175
    t_77 = torch.ops.aten.t.default(_param_constant175);  _param_constant175 = None
    _param_constant176 = self._param_constant176
    addmm_76 = torch.ops.aten.addmm.default(_param_constant176, view_109, t_77);  _param_constant176 = view_109 = t_77 = None
    view_110 = torch.ops.aten.view.default(addmm_76, [1, 2, 96]);  addmm_76 = None
    silu_43 = torch.ops.aten.silu.default(view_110);  view_110 = None
    view_111 = torch.ops.aten.view.default(silu_43, [2, 96]);  silu_43 = None
    _param_constant177 = self._param_constant177
    t_78 = torch.ops.aten.t.default(_param_constant177);  _param_constant177 = None
    _param_constant178 = self._param_constant178
    addmm_77 = torch.ops.aten.addmm.default(_param_constant178, view_111, t_78);  _param_constant178 = view_111 = t_78 = None
    view_112 = torch.ops.aten.view.default(addmm_77, [1, 2, 48]);  addmm_77 = None
    silu_44 = torch.ops.aten.silu.default(view_112);  view_112 = None
    _param_constant179 = self._param_constant179
    t_79 = torch.ops.aten.t.default(_param_constant179);  _param_constant179 = None
    _param_constant180 = self._param_constant180
    addmm_78 = torch.ops.aten.addmm.default(_param_constant180, getitem_42, t_79);  _param_constant180 = t_79 = None
    silu_45 = torch.ops.aten.silu.default(addmm_78);  addmm_78 = None
    view_113 = torch.ops.aten.view.default(silu_44, [1, 96])
    select_82 = torch.ops.aten.select.int(silu_44, 1, 0)
    select_83 = torch.ops.aten.select.int(silu_44, 1, 1);  silu_44 = None
    sub_22 = torch.ops.aten.sub.Tensor(select_82, select_83);  select_82 = select_83 = None
    view_114 = torch.ops.aten.view.default(stack_2, [1, 24])
    cat_48 = torch.ops.aten.cat.default([silu_45, view_113, sub_22, view_114, cat_43], 1);  silu_45 = view_113 = sub_22 = view_114 = cat_43 = None
    _param_constant181 = self._param_constant181
    t_80 = torch.ops.aten.t.default(_param_constant181);  _param_constant181 = None
    _param_constant182 = self._param_constant182
    addmm_79 = torch.ops.aten.addmm.default(_param_constant182, cat_48, t_80);  _param_constant182 = cat_48 = t_80 = None
    silu_46 = torch.ops.aten.silu.default(addmm_79);  addmm_79 = None
    _param_constant183 = self._param_constant183
    t_81 = torch.ops.aten.t.default(_param_constant183);  _param_constant183 = None
    _param_constant184 = self._param_constant184
    addmm_80 = torch.ops.aten.addmm.default(_param_constant184, silu_46, t_81);  _param_constant184 = silu_46 = t_81 = None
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
    view_115 = torch.ops.aten.view.default(cat_49, [3, 171]);  cat_49 = None
    _param_constant191 = self._param_constant191
    t_85 = torch.ops.aten.t.default(_param_constant191);  _param_constant191 = None
    _param_constant192 = self._param_constant192
    addmm_84 = torch.ops.aten.addmm.default(_param_constant192, view_115, t_85);  _param_constant192 = view_115 = t_85 = None
    view_116 = torch.ops.aten.view.default(addmm_84, [1, 3, 96]);  addmm_84 = None
    silu_50 = torch.ops.aten.silu.default(view_116);  view_116 = None
    view_117 = torch.ops.aten.view.default(silu_50, [3, 96]);  silu_50 = None
    _param_constant193 = self._param_constant193
    t_86 = torch.ops.aten.t.default(_param_constant193);  _param_constant193 = None
    _param_constant194 = self._param_constant194
    addmm_85 = torch.ops.aten.addmm.default(_param_constant194, view_117, t_86);  _param_constant194 = view_117 = t_86 = None
    view_118 = torch.ops.aten.view.default(addmm_85, [1, 3, 64]);  addmm_85 = None
    silu_51 = torch.ops.aten.silu.default(view_118);  view_118 = None
    any_14 = torch.ops.aten.any.dim(gather_12, -1, True)
    mul_115 = torch.ops.aten.mul.Tensor(silu_51, any_14);  silu_51 = any_14 = None
    sum_66 = torch.ops.aten.sum.dim_IntList(mul_94, [-1], True)
    mul_116 = torch.ops.aten.mul.Tensor(mul_115, sum_66);  sum_66 = None
    sum_67 = torch.ops.aten.sum.dim_IntList(mul_116, [1]);  mul_116 = None
    sum_68 = torch.ops.aten.sum.dim_IntList(mul_115, [1])
    cat_50 = torch.ops.aten.cat.default([silu_49, sum_67, sum_68], 1);  silu_49 = sum_67 = sum_68 = None
    unsqueeze_112 = torch.ops.aten.unsqueeze.default(cat_50, 1);  cat_50 = None
    expand_36 = torch.ops.aten.expand.default(unsqueeze_112, [-1, 3, -1]);  unsqueeze_112 = None
    cat_51 = torch.ops.aten.cat.default([mul_115, expand_36], -1);  mul_115 = expand_36 = None
    view_119 = torch.ops.aten.view.default(cat_51, [3, 240]);  cat_51 = None
    _param_constant195 = self._param_constant195
    t_87 = torch.ops.aten.t.default(_param_constant195);  _param_constant195 = None
    _param_constant196 = self._param_constant196
    addmm_86 = torch.ops.aten.addmm.default(_param_constant196, view_119, t_87);  _param_constant196 = view_119 = t_87 = None
    view_120 = torch.ops.aten.view.default(addmm_86, [1, 3, 96]);  addmm_86 = None
    silu_52 = torch.ops.aten.silu.default(view_120);  view_120 = None
    view_121 = torch.ops.aten.view.default(silu_52, [3, 96]);  silu_52 = None
    _param_constant197 = self._param_constant197
    t_88 = torch.ops.aten.t.default(_param_constant197);  _param_constant197 = None
    _param_constant198 = self._param_constant198
    addmm_87 = torch.ops.aten.addmm.default(_param_constant198, view_121, t_88);  _param_constant198 = view_121 = t_88 = None
    view_122 = torch.ops.aten.view.default(addmm_87, [1, 3, 6]);  addmm_87 = None
    div_61 = torch.ops.aten.div.Tensor(view_122, 3.0);  view_122 = None
    tanh_4 = torch.ops.aten.tanh.default(div_61);  div_61 = None
    mul_117 = torch.ops.aten.mul.Tensor(tanh_4, 3);  tanh_4 = None
    mul_118 = torch.ops.aten.mul.Tensor(mul_94, mul_117);  mul_94 = None
    sum_69 = torch.ops.aten.sum.dim_IntList(mul_118, [1, 2], True);  mul_118 = None
    sub_23 = torch.ops.aten.sub.Tensor(mul_117, sum_69);  mul_117 = sum_69 = None
    mul_119 = torch.ops.aten.mul.Tensor(sub_23, gather_12);  sub_23 = gather_12 = None
    unsqueeze_113 = torch.ops.aten.unsqueeze.default(bitwise_and_18, 1);  bitwise_and_18 = None
    mul_120 = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_113);  mul_119 = unsqueeze_113 = None
    zeros_like_4 = torch.ops.aten.zeros_like.default(add_61, pin_memory = False)
    view_123 = torch.ops.aten.view.default(zeros_like_4, [-1, 30, 6]);  zeros_like_4 = None
    unsqueeze_114 = torch.ops.aten.unsqueeze.default(getitem_49, 2);  getitem_49 = None
    expand_37 = torch.ops.aten.expand.default(unsqueeze_114, [-1, -1, 6]);  unsqueeze_114 = None
    scatter = torch.ops.aten.scatter.src(view_123, 1, expand_37, mul_120);  view_123 = expand_37 = mul_120 = None
    view_124 = torch.ops.aten.view.default(scatter, [1, 180]);  scatter = None
    add_66 = torch.ops.aten.add.Tensor(add_61, view_124);  add_61 = view_124 = None
    view_125 = torch.ops.aten.view.default(view_70, [1, 30, 6])
    any_15 = torch.ops.aten.any.dim(view_125, 2)
    sum_70 = torch.ops.aten.sum.dim_IntList(any_15, [1], True);  any_15 = None
    slice_77 = torch.ops.aten.slice.Tensor(arg0_1, 1, 167, 168)
    gt_27 = torch.ops.aten.gt.Scalar(slice_77, 0.5);  slice_77 = None
    ge_8 = torch.ops.aten.ge.Scalar(sum_70, 4)
    bitwise_and_19 = torch.ops.aten.bitwise_and.Tensor(gt_27, ge_8);  gt_27 = ge_8 = bitwise_and_19 = None
    bitwise_not_23 = torch.ops.aten.bitwise_not.default(view_70)
    masked_fill_13 = torch.ops.aten.masked_fill.Scalar(add_66, bitwise_not_23, -1000000000.0);  bitwise_not_23 = None
    _log_softmax_2 = torch.ops.aten._log_softmax.default(masked_fill_13, 1, False);  masked_fill_13 = None
    exp_3 = torch.ops.aten.exp.default(_log_softmax_2)
    mul_121 = torch.ops.aten.mul.Tensor(exp_3, view_70);  exp_3 = None
    permute_1 = torch.ops.aten.permute.default(stack_3, [0, 3, 1, 2, 4]);  stack_3 = None
    clone_2 = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
    _unsafe_view_4 = torch.ops.aten._unsafe_view.default(clone_2, [1, 5, 100]);  clone_2 = None
    unsqueeze_115 = torch.ops.aten.unsqueeze.default(_unsafe_view_4, 1);  _unsafe_view_4 = None
    expand_38 = torch.ops.aten.expand.default(unsqueeze_115, [-1, 6, -1, -1]);  unsqueeze_115 = None
    clone_3 = torch.ops.aten.clone.default(expand_38, memory_format = torch.contiguous_format);  expand_38 = None
    _unsafe_view_5 = torch.ops.aten._unsafe_view.default(clone_3, [1, 30, 100]);  clone_3 = None
    view_126 = torch.ops.aten.view.default(cat_26, [1, 30, 47]);  cat_26 = None
    _to_copy_43 = torch.ops.aten._to_copy.default(view_125, dtype = torch.float32);  view_125 = None
    view_127 = torch.ops.aten.view.default(mul_121, [1, 30, 6])
    clamp_7 = torch.ops.aten.clamp.default(_log_softmax_2, -10.0, 0.0)
    view_128 = torch.ops.aten.view.default(clamp_7, [1, 30, 6]);  clamp_7 = None
    div_62 = torch.ops.aten.div.Tensor(view_128, 5.0);  view_128 = None
    cat_52 = torch.ops.aten.cat.default([view_126, _unsafe_view_5, _to_copy_43, view_127, div_62], 2);  view_126 = _unsafe_view_5 = _to_copy_43 = view_127 = div_62 = None
    view_129 = torch.ops.aten.view.default(stack_2, [1, 24]);  stack_2 = None
    _softmax_6 = torch.ops.aten._softmax.default(add_65, 1, False)
    _to_copy_44 = torch.ops.aten._to_copy.default(sum_70, dtype = torch.float32);  sum_70 = None
    div_63 = torch.ops.aten.div.Tensor(_to_copy_44, 20.0);  _to_copy_44 = None
    amax_19 = torch.ops.aten.amax.default(mul_121, [1], True)
    mul_122 = torch.ops.aten.mul.Tensor(mul_121, _log_softmax_2);  mul_121 = _log_softmax_2 = None
    sum_71 = torch.ops.aten.sum.dim_IntList(mul_122, [1], True);  mul_122 = None
    neg_11 = torch.ops.aten.neg.default(sum_71);  sum_71 = None
    div_64 = torch.ops.aten.div.Tensor(neg_11, 3);  neg_11 = None
    cat_53 = torch.ops.aten.cat.default([getitem_42, view_129, _softmax_6, div_63, amax_19, div_64], 1);  getitem_42 = view_129 = _softmax_6 = div_63 = amax_19 = div_64 = None
    slice_78 = torch.ops.aten.slice.Tensor(arg0_1, 1, 0, 30)
    view_130 = torch.ops.aten.view.default(slice_78, [-1, 6, 5]);  slice_78 = None
    slice_79 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 9223372036854775807)
    sum_72 = torch.ops.aten.sum.dim_IntList(view_130, [1])
    amax_20 = torch.ops.aten.amax.default(view_130, [1]);  view_130 = None
    cat_54 = torch.ops.aten.cat.default([cat_53, slice_79, sum_72, amax_20], 1);  slice_79 = sum_72 = amax_20 = None
    _param_constant199 = self._param_constant199
    t_89 = torch.ops.aten.t.default(_param_constant199);  _param_constant199 = None
    _param_constant200 = self._param_constant200
    addmm_88 = torch.ops.aten.addmm.default(_param_constant200, cat_54, t_89);  _param_constant200 = cat_54 = t_89 = None
    silu_53 = torch.ops.aten.silu.default(addmm_88);  addmm_88 = None
    _param_constant201 = self._param_constant201
    t_90 = torch.ops.aten.t.default(_param_constant201);  _param_constant201 = None
    _param_constant202 = self._param_constant202
    addmm_89 = torch.ops.aten.addmm.default(_param_constant202, silu_53, t_90);  _param_constant202 = silu_53 = t_90 = None
    silu_54 = torch.ops.aten.silu.default(addmm_89);  addmm_89 = None
    _param_constant203 = self._param_constant203
    t_91 = torch.ops.aten.t.default(_param_constant203);  _param_constant203 = None
    _param_constant204 = self._param_constant204
    addmm_90 = torch.ops.aten.addmm.default(_param_constant204, silu_54, t_91);  _param_constant204 = silu_54 = t_91 = None
    div_65 = torch.ops.aten.div.Tensor(addmm_90, 0.85);  addmm_90 = None
    tanh_5 = torch.ops.aten.tanh.default(div_65);  div_65 = None
    mul_123 = torch.ops.aten.mul.Tensor(tanh_5, 0.85);  tanh_5 = None
    slice_80 = torch.ops.aten.slice.Tensor(mul_123, 1, 0, 1)
    slice_81 = torch.ops.aten.slice.Tensor(mul_123, 1, 1, 9223372036854775807)
    slice_82 = torch.ops.aten.slice.Tensor(mul_123, 1, 0, 1);  mul_123 = None
    neg_12 = torch.ops.aten.neg.default(slice_82);  slice_82 = None
    cat_55 = torch.ops.aten.cat.default([slice_80, slice_81, neg_12], 1);  slice_80 = slice_81 = neg_12 = None
    _param_constant205 = self._param_constant205
    t_92 = torch.ops.aten.t.default(_param_constant205);  _param_constant205 = None
    _param_constant206 = self._param_constant206
    addmm_91 = torch.ops.aten.addmm.default(_param_constant206, cat_53, t_92);  _param_constant206 = cat_53 = t_92 = None
    silu_55 = torch.ops.aten.silu.default(addmm_91);  addmm_91 = None
    view_131 = torch.ops.aten.view.default(cat_52, [30, 165])
    _param_constant207 = self._param_constant207
    t_93 = torch.ops.aten.t.default(_param_constant207);  _param_constant207 = None
    _param_constant208 = self._param_constant208
    addmm_92 = torch.ops.aten.addmm.default(_param_constant208, view_131, t_93);  _param_constant208 = view_131 = t_93 = None
    view_132 = torch.ops.aten.view.default(addmm_92, [1, 30, 80]);  addmm_92 = None
    silu_56 = torch.ops.aten.silu.default(view_132);  view_132 = None
    view_133 = torch.ops.aten.view.default(silu_56, [30, 80]);  silu_56 = None
    _param_constant209 = self._param_constant209
    t_94 = torch.ops.aten.t.default(_param_constant209);  _param_constant209 = None
    _param_constant210 = self._param_constant210
    addmm_93 = torch.ops.aten.addmm.default(_param_constant210, view_133, t_94);  _param_constant210 = view_133 = t_94 = None
    view_134 = torch.ops.aten.view.default(addmm_93, [1, 30, 48]);  addmm_93 = None
    silu_57 = torch.ops.aten.silu.default(view_134);  view_134 = None
    slice_83 = torch.ops.aten.slice.Tensor(cat_52, 2, -12, -6)
    sum_73 = torch.ops.aten.sum.dim_IntList(slice_83, [2], True);  slice_83 = None
    mul_124 = torch.ops.aten.mul.Tensor(silu_57, sum_73);  sum_73 = None
    sum_74 = torch.ops.aten.sum.dim_IntList(mul_124, [1]);  mul_124 = None
    cat_56 = torch.ops.aten.cat.default([silu_55, sum_74], 1);  silu_55 = sum_74 = None
    unsqueeze_116 = torch.ops.aten.unsqueeze.default(cat_56, 1);  cat_56 = None
    expand_39 = torch.ops.aten.expand.default(unsqueeze_116, [-1, 30, -1]);  unsqueeze_116 = None
    cat_57 = torch.ops.aten.cat.default([silu_57, expand_39], 2);  silu_57 = expand_39 = None
    view_135 = torch.ops.aten.view.default(cat_57, [30, 144]);  cat_57 = None
    _param_constant211 = self._param_constant211
    t_95 = torch.ops.aten.t.default(_param_constant211);  _param_constant211 = None
    _param_constant212 = self._param_constant212
    addmm_94 = torch.ops.aten.addmm.default(_param_constant212, view_135, t_95);  _param_constant212 = view_135 = t_95 = None
    view_136 = torch.ops.aten.view.default(addmm_94, [1, 30, 64]);  addmm_94 = None
    silu_58 = torch.ops.aten.silu.default(view_136);  view_136 = None
    view_137 = torch.ops.aten.view.default(silu_58, [30, 64]);  silu_58 = None
    _param_constant213 = self._param_constant213
    t_96 = torch.ops.aten.t.default(_param_constant213);  _param_constant213 = None
    _param_constant214 = self._param_constant214
    addmm_95 = torch.ops.aten.addmm.default(_param_constant214, view_137, t_96);  _param_constant214 = view_137 = t_96 = None
    view_138 = torch.ops.aten.view.default(addmm_95, [1, 30, 7]);  addmm_95 = None
    slice_84 = torch.ops.aten.slice.Tensor(cat_52, 2, -18, -12);  cat_52 = None
    slice_85 = torch.ops.aten.slice.Tensor(view_138, 2, 1, 9223372036854775807)
    mul_125 = torch.ops.aten.mul.Tensor(slice_85, slice_84)
    sum_75 = torch.ops.aten.sum.dim_IntList(mul_125, [2], True);  mul_125 = None
    sum_76 = torch.ops.aten.sum.dim_IntList(slice_84, [2], True);  slice_84 = None
    clamp_8 = torch.ops.aten.clamp.default(sum_76, 1.0);  sum_76 = None
    div_66 = torch.ops.aten.div.Tensor(sum_75, clamp_8);  sum_75 = clamp_8 = None
    sub_24 = torch.ops.aten.sub.Tensor(slice_85, div_66);  slice_85 = div_66 = None
    slice_86 = torch.ops.aten.slice.Tensor(view_138, 2, 0, 1);  view_138 = None
    div_67 = torch.ops.aten.div.Tensor(slice_86, 2.5);  slice_86 = None
    tanh_6 = torch.ops.aten.tanh.default(div_67);  div_67 = None
    mul_126 = torch.ops.aten.mul.Tensor(tanh_6, 2.5);  tanh_6 = None
    div_68 = torch.ops.aten.div.Tensor(sub_24, 1.5);  sub_24 = None
    tanh_7 = torch.ops.aten.tanh.default(div_68);  div_68 = None
    mul_127 = torch.ops.aten.mul.Tensor(tanh_7, 1.5);  tanh_7 = None
    add_67 = torch.ops.aten.add.Tensor(mul_126, mul_127);  mul_126 = mul_127 = None
    view_139 = torch.ops.aten.view.default(add_67, [1, 180]);  add_67 = None
    mul_128 = torch.ops.aten.mul.Tensor(view_70, 0.392);  view_70 = None
    slice_87 = torch.ops.aten.slice.Tensor(arg0_1, 1, 167, 168)
    mul_129 = torch.ops.aten.mul.Tensor(mul_128, slice_87);  mul_128 = slice_87 = None
    mul_130 = torch.ops.aten.mul.Tensor(mul_129, view_139);  mul_129 = view_139 = None
    add_68 = torch.ops.aten.add.Tensor(add_66, mul_130);  add_66 = mul_130 = None
    slice_88 = torch.ops.aten.slice.Tensor(arg0_1, 1, 167, 168)
    mul_131 = torch.ops.aten.mul.Tensor(slice_88, 0.98);  slice_88 = None
    mul_132 = torch.ops.aten.mul.Tensor(mul_131, cat_55);  mul_131 = cat_55 = None
    add_69 = torch.ops.aten.add.Tensor(add_65, mul_132);  add_65 = mul_132 = None
    _softmax_7 = torch.ops.aten._softmax.default(add_69, -1, False)
    select_84 = torch.ops.aten.select.int(_softmax_7, 1, 0)
    select_85 = torch.ops.aten.select.int(_softmax_7, 1, 2);  _softmax_7 = None
    sub_25 = torch.ops.aten.sub.Tensor(select_84, select_85);  select_84 = select_85 = None
    slice_89 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view_140 = torch.ops.aten.view.default(slice_89, [1, 2, 62]);  slice_89 = None
    slice_90 = torch.ops.aten.slice.Tensor(view_140, 2, 25, 50)
    view_141 = torch.ops.aten.view.default(slice_90, [1, 2, 5, 5]);  slice_90 = None
    slice_91 = torch.ops.aten.slice.Tensor(arg0_1, 1, 30, 154)
    view_142 = torch.ops.aten.view.default(slice_91, [1, 2, 62]);  slice_91 = None
    slice_92 = torch.ops.aten.slice.Tensor(view_142, 2, 0, 25)
    view_143 = torch.ops.aten.view.default(slice_92, [1, 2, 5, 5]);  slice_92 = None
    slice_93 = torch.ops.aten.slice.Tensor(view_142, 2, 25, 50)
    view_144 = torch.ops.aten.view.default(slice_93, [1, 2, 5, 5]);  slice_93 = None
    slice_94 = torch.ops.aten.slice.Tensor(view_142, 2, 50, 55)
    unsqueeze_117 = torch.ops.aten.unsqueeze.default(slice_94, 3);  slice_94 = None
    gt_28 = torch.ops.aten.gt.Scalar(unsqueeze_117, 0.999);  unsqueeze_117 = None
    mul_133 = torch.ops.aten.mul.Tensor(view_144, gt_28);  view_144 = gt_28 = None
    _tensor_constant22 = self._tensor_constant22
    expand_40 = torch.ops.aten.expand.default(_tensor_constant22, [1, 2, 5, 5]);  _tensor_constant22 = None
    gather_14 = torch.ops.aten.gather.default(mul_133, -1, expand_40);  mul_133 = expand_40 = None
    add_70 = torch.ops.aten.add.Tensor(view_143, gather_14)
    _tensor_constant23 = self._tensor_constant23
    mul_134 = torch.ops.aten.mul.Tensor(view_143, _tensor_constant23);  _tensor_constant23 = None
    sum_77 = torch.ops.aten.sum.dim_IntList(mul_134, [-1]);  mul_134 = None
    _to_copy_45 = torch.ops.aten._to_copy.default(sum_77, dtype = torch.int64);  sum_77 = None
    _tensor_constant24 = self._tensor_constant24
    index_14 = torch.ops.aten.index.Tensor(_tensor_constant24, [_to_copy_45]);  _tensor_constant24 = _to_copy_45 = None
    sum_78 = torch.ops.aten.sum.dim_IntList(index_14, [-1]);  index_14 = None
    _tensor_constant23_1 = self._tensor_constant23
    unsqueeze_118 = torch.ops.aten.unsqueeze.default(_tensor_constant23_1, 1);  _tensor_constant23_1 = None
    mul_135 = torch.ops.aten.mul.Tensor(add_70, unsqueeze_118);  unsqueeze_118 = None
    sum_79 = torch.ops.aten.sum.dim_IntList(mul_135, [-2]);  mul_135 = None
    _to_copy_46 = torch.ops.aten._to_copy.default(sum_79, dtype = torch.int64);  sum_79 = None
    _tensor_constant24_1 = self._tensor_constant24
    index_15 = torch.ops.aten.index.Tensor(_tensor_constant24_1, [_to_copy_46]);  _tensor_constant24_1 = _to_copy_46 = None
    select_86 = torch.ops.aten.select.int(index_15, 4, 0);  index_15 = None
    _tensor_constant23_2 = self._tensor_constant23
    unsqueeze_119 = torch.ops.aten.unsqueeze.default(_tensor_constant23_2, 1);  _tensor_constant23_2 = None
    mul_136 = torch.ops.aten.mul.Tensor(view_143, unsqueeze_119);  view_143 = unsqueeze_119 = None
    sum_80 = torch.ops.aten.sum.dim_IntList(mul_136, [-2]);  mul_136 = None
    _to_copy_47 = torch.ops.aten._to_copy.default(sum_80, dtype = torch.int64);  sum_80 = None
    _tensor_constant24_2 = self._tensor_constant24
    index_16 = torch.ops.aten.index.Tensor(_tensor_constant24_2, [_to_copy_47]);  _tensor_constant24_2 = _to_copy_47 = None
    select_87 = torch.ops.aten.select.int(index_16, 4, 1);  index_16 = None
    add_71 = torch.ops.aten.add.Tensor(select_86, select_87);  select_86 = select_87 = None
    transpose_16 = torch.ops.aten.transpose.int(add_71, 2, 3);  add_71 = None
    add_72 = torch.ops.aten.add.Tensor(sum_78, 1)
    gt_29 = torch.ops.aten.gt.Scalar(sum_78, 0)
    mul_137 = torch.ops.aten.mul.Tensor(add_72, gt_29);  add_72 = gt_29 = None
    add_73 = torch.ops.aten.add.Tensor(transpose_16, 1)
    gt_30 = torch.ops.aten.gt.Scalar(transpose_16, 0)
    mul_138 = torch.ops.aten.mul.Tensor(add_73, gt_30);  add_73 = gt_30 = None
    add_74 = torch.ops.aten.add.Tensor(mul_137, mul_138);  mul_137 = mul_138 = None
    add_75 = torch.ops.aten.add.Tensor(sum_78, transpose_16);  sum_78 = transpose_16 = None
    eq_23 = torch.ops.aten.eq.Scalar(add_75, 0);  add_75 = None
    add_76 = torch.ops.aten.add.Tensor(add_74, eq_23);  add_74 = eq_23 = None
    select_88 = torch.ops.aten.select.int(view_142, 2, 61)
    mul_139 = torch.ops.aten.mul.Tensor(select_88, 200);  select_88 = None
    select_89 = torch.ops.aten.select.int(view_142, 2, 60);  view_142 = None
    mul_140 = torch.ops.aten.mul.Tensor(select_89, 7);  select_89 = None
    round_13 = torch.ops.aten.round.default(mul_140);  mul_140 = None
    _to_copy_48 = torch.ops.aten._to_copy.default(round_13, dtype = torch.int64);  round_13 = None
    _tensor_constant25 = self._tensor_constant25
    index_17 = torch.ops.aten.index.Tensor(_tensor_constant25, [_to_copy_48]);  _tensor_constant25 = _to_copy_48 = None
    mul_141 = torch.ops.aten.mul.Tensor(gather_14, add_76);  gather_14 = None
    sum_81 = torch.ops.aten.sum.dim_IntList(mul_141, [2, 3]);  mul_141 = None
    add_77 = torch.ops.aten.add.Tensor(mul_139, sum_81);  mul_139 = sum_81 = None
    sub_26 = torch.ops.aten.sub.Tensor(add_77, index_17);  add_77 = index_17 = None
    clamp_min_10 = torch.ops.aten.clamp_min.default(sub_26, 0);  sub_26 = clamp_min_10 = None
    sum_82 = torch.ops.aten.sum.dim_IntList(add_70, [-1])
    sum_83 = torch.ops.aten.sum.dim_IntList(add_70, [-2])
    _tensor_constant26 = self._tensor_constant26
    expand_41 = torch.ops.aten.expand.default(_tensor_constant26, [1, 2, 5, 5]);  _tensor_constant26 = None
    gather_15 = torch.ops.aten.gather.default(add_70, -1, expand_41);  add_70 = expand_41 = None
    sum_84 = torch.ops.aten.sum.dim_IntList(gather_15, [-2])
    eq_24 = torch.ops.aten.eq.Scalar(sum_82, 5)
    sum_85 = torch.ops.aten.sum.dim_IntList(eq_24, [-1]);  eq_24 = None
    mul_142 = torch.ops.aten.mul.Tensor(sum_85, 2);  sum_85 = None
    eq_25 = torch.ops.aten.eq.Scalar(sum_83, 5)
    sum_86 = torch.ops.aten.sum.dim_IntList(eq_25, [-1]);  eq_25 = None
    mul_143 = torch.ops.aten.mul.Tensor(sum_86, 7);  sum_86 = None
    add_78 = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None
    eq_26 = torch.ops.aten.eq.Scalar(sum_84, 5)
    sum_87 = torch.ops.aten.sum.dim_IntList(eq_26, [-1]);  eq_26 = None
    mul_144 = torch.ops.aten.mul.Tensor(sum_87, 10);  sum_87 = None
    add_79 = torch.ops.aten.add.Tensor(add_78, mul_144);  add_78 = mul_144 = add_79 = None
    _tensor_constant26_1 = self._tensor_constant26
    expand_42 = torch.ops.aten.expand.default(_tensor_constant26_1, [1, 2, 5, 5]);  _tensor_constant26_1 = None
    unsqueeze_120 = torch.ops.aten.unsqueeze.default(sum_83, 2);  sum_83 = None
    expand_43 = torch.ops.aten.expand.default(unsqueeze_120, [1, 2, 5, 5]);  unsqueeze_120 = None
    gather_16 = torch.ops.aten.gather.default(expand_43, -1, expand_42);  expand_43 = None
    sum_88 = torch.ops.aten.sum.dim_IntList(view_141, [-1], True)
    rsub_3 = torch.ops.aten.rsub.Scalar(gather_15, 1)
    rsub_4 = torch.ops.aten.rsub.Scalar(sum_88, 1);  sum_88 = None
    add_80 = torch.ops.aten.add.Tensor(rsub_4, view_141);  rsub_4 = None
    mul_145 = torch.ops.aten.mul.Tensor(rsub_3, add_80);  rsub_3 = add_80 = None
    slice_95 = torch.ops.aten.slice.Tensor(view_140, 2, 50, 55);  view_140 = None
    unsqueeze_121 = torch.ops.aten.unsqueeze.default(slice_95, 3);  slice_95 = None
    mul_146 = torch.ops.aten.mul.Tensor(unsqueeze_121, view_141);  unsqueeze_121 = None
    gather_17 = torch.ops.aten.gather.default(add_76, -1, expand_42);  add_76 = expand_42 = None
    mul_147 = torch.ops.aten.mul.Tensor(gather_17, mul_145);  gather_17 = None
    div_69 = torch.ops.aten.div.Tensor(mul_147, 5);  mul_147 = None
    div_70 = torch.ops.aten.div.Tensor(gather_16, 5)
    eq_27 = torch.ops.aten.eq.Scalar(gather_16, 4);  gather_16 = None
    mul_148 = torch.ops.aten.mul.Tensor(eq_27, mul_145);  eq_27 = None
    unsqueeze_122 = torch.ops.aten.unsqueeze.default(sum_82, 3);  sum_82 = None
    eq_28 = torch.ops.aten.eq.Scalar(unsqueeze_122, 4);  unsqueeze_122 = None
    mul_149 = torch.ops.aten.mul.Tensor(eq_28, mul_145);  eq_28 = None
    stack_10 = torch.ops.aten.stack.default([gather_15, view_141, mul_145, mul_146, div_69, div_70, mul_148, mul_149], -1);  gather_15 = view_141 = mul_145 = mul_146 = div_69 = div_70 = mul_148 = mul_149 = None
    permute_2 = torch.ops.aten.permute.default(stack_10, [0, 3, 1, 2, 4]);  stack_10 = None
    clone_4 = torch.ops.aten.clone.default(permute_2, memory_format = torch.contiguous_format);  permute_2 = None
    _unsafe_view_6 = torch.ops.aten._unsafe_view.default(clone_4, [1, 5, 80]);  clone_4 = None
    slice_96 = torch.ops.aten.slice.Tensor(arg0_1, 1, 171, 172)
    gt_31 = torch.ops.aten.gt.Scalar(slice_96, 0);  slice_96 = None
    slice_97 = torch.ops.aten.slice.Tensor(arg0_1, 1, 154, 159)
    slice_98 = torch.ops.aten.slice.Tensor(arg0_1, 1, 159, 164)
    where_10 = torch.ops.aten.where.self(gt_31, slice_97, slice_98);  gt_31 = slice_97 = slice_98 = None
    transpose_17 = torch.ops.aten.transpose.int(sum_84, 1, 2);  sum_84 = None
    div_71 = torch.ops.aten.div.Tensor(transpose_17, 5);  transpose_17 = None
    unsqueeze_123 = torch.ops.aten.unsqueeze.default(where_10, -1);  where_10 = None
    select_90 = torch.ops.aten.select.int(arg0_1, 1, 170)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(sub_25, 2)
    rsub_5 = torch.ops.aten.rsub.Scalar(pow_1, 1.0);  pow_1 = None
    stack_11 = torch.ops.aten.stack.default([select_90, sub_25, rsub_5], -1);  select_90 = sub_25 = rsub_5 = None
    unsqueeze_124 = torch.ops.aten.unsqueeze.default(stack_11, 1);  stack_11 = None
    expand_44 = torch.ops.aten.expand.default(unsqueeze_124, [1, 5, 3]);  unsqueeze_124 = None
    cat_58 = torch.ops.aten.cat.default([div_71, unsqueeze_123, expand_44], -1);  div_71 = unsqueeze_123 = expand_44 = None
    cat_59 = torch.ops.aten.cat.default([_unsafe_view_6, cat_58], -1);  _unsafe_view_6 = cat_58 = None
    view_145 = torch.ops.aten.view.default(cat_59, [5, 86]);  cat_59 = None
    _param_constant215 = self._param_constant215
    t_97 = torch.ops.aten.t.default(_param_constant215);  _param_constant215 = None
    _param_constant216 = self._param_constant216
    addmm_96 = torch.ops.aten.addmm.default(_param_constant216, view_145, t_97);  _param_constant216 = view_145 = t_97 = None
    view_146 = torch.ops.aten.view.default(addmm_96, [1, 5, 64]);  addmm_96 = None
    silu_59 = torch.ops.aten.silu.default(view_146);  view_146 = None
    view_147 = torch.ops.aten.view.default(silu_59, [5, 64]);  silu_59 = None
    _param_constant217 = self._param_constant217
    t_98 = torch.ops.aten.t.default(_param_constant217);  _param_constant217 = None
    _param_constant218 = self._param_constant218
    addmm_97 = torch.ops.aten.addmm.default(_param_constant218, view_147, t_98);  _param_constant218 = view_147 = t_98 = None
    view_148 = torch.ops.aten.view.default(addmm_97, [1, 5, 48]);  addmm_97 = None
    silu_60 = torch.ops.aten.silu.default(view_148);  view_148 = None
    view_149 = torch.ops.aten.view.default(silu_60, [5, 48]);  silu_60 = None
    _param_constant219 = self._param_constant219
    t_99 = torch.ops.aten.t.default(_param_constant219);  _param_constant219 = None
    _param_constant220 = self._param_constant220
    addmm_98 = torch.ops.aten.addmm.default(_param_constant220, view_149, t_99);  _param_constant220 = view_149 = t_99 = None
    view_150 = torch.ops.aten.view.default(addmm_98, [1, 5, 8]);  addmm_98 = None
    tanh_8 = torch.ops.aten.tanh.default(view_150);  view_150 = None
    view_151 = torch.ops.aten.view.default(tanh_8, [1, 40]);  tanh_8 = None
    mul_150 = torch.ops.aten.mul.Tensor(view_151, 0.1);  view_151 = None
    slice_99 = torch.ops.aten.slice.Tensor(add_68, 1, 40, 179)
    mul_151 = torch.ops.aten.mul.Tensor(slice_99, 0.0);  slice_99 = None
    slice_100 = torch.ops.aten.slice.Tensor(add_68, 1, 0, 1)
    full_like = torch.ops.aten.full_like.default(slice_100, 296.0, pin_memory = False);  slice_100 = None
    cat_60 = torch.ops.aten.cat.default([mul_150, mul_151, full_like], 1);  mul_150 = mul_151 = full_like = None
    slice_101 = torch.ops.aten.slice.Tensor(arg0_1, 1, 168, 169);  arg0_1 = None
    gt_32 = torch.ops.aten.gt.Scalar(slice_101, 0.5);  slice_101 = None
    where_11 = torch.ops.aten.where.self(gt_32, cat_60, add_68);  gt_32 = cat_60 = add_68 = None
    return (where_11, add_69)
