"""Single-position PyTorch graph. Generated from the frozen BroadVirtue agent."""
import torch
from torch import device
def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1):
    _param_constant0 = self._param_constant0
    t = torch.ops.aten.t.default(_param_constant0);  _param_constant0 = None
    _param_constant1 = self._param_constant1
    addmm = torch.ops.aten.addmm.default(_param_constant1, arg1_1, t);  _param_constant1 = t = None
    silu = torch.ops.aten.silu.default(addmm);  addmm = None
    unsqueeze = torch.ops.aten.unsqueeze.default(silu, 1);  silu = None
    expand = torch.ops.aten.expand.default(unsqueeze, [-1, 24, -1]);  unsqueeze = None
    cat = torch.ops.aten.cat.default([arg0_1, expand], 2);  arg0_1 = expand = None
    cat_1 = torch.ops.aten.cat.default([cat, arg6_1], 2)
    view = torch.ops.aten.view.default(cat_1, [24, 128]);  cat_1 = None
    _param_constant2 = self._param_constant2
    t_1 = torch.ops.aten.t.default(_param_constant2);  _param_constant2 = None
    _param_constant3 = self._param_constant3
    addmm_1 = torch.ops.aten.addmm.default(_param_constant3, view, t_1);  _param_constant3 = view = t_1 = None
    view_1 = torch.ops.aten.view.default(addmm_1, [1, 24, 64]);  addmm_1 = None
    silu_1 = torch.ops.aten.silu.default(view_1);  view_1 = None
    view_2 = torch.ops.aten.view.default(silu_1, [24, 64]);  silu_1 = None
    _param_constant4 = self._param_constant4
    t_2 = torch.ops.aten.t.default(_param_constant4);  _param_constant4 = None
    _param_constant5 = self._param_constant5
    addmm_2 = torch.ops.aten.addmm.default(_param_constant5, view_2, t_2);  _param_constant5 = view_2 = t_2 = None
    view_3 = torch.ops.aten.view.default(addmm_2, [1, 24, 32]);  addmm_2 = None
    silu_2 = torch.ops.aten.silu.default(view_3);  view_3 = None
    view_4 = torch.ops.aten.view.default(silu_2, [24, 32])
    _param_constant6 = self._param_constant6
    t_3 = torch.ops.aten.t.default(_param_constant6);  _param_constant6 = None
    _param_constant7 = self._param_constant7
    addmm_3 = torch.ops.aten.addmm.default(_param_constant7, view_4, t_3);  _param_constant7 = view_4 = t_3 = None
    view_5 = torch.ops.aten.view.default(addmm_3, [1, 24, 6]);  addmm_3 = None
    select = torch.ops.aten.select.int(arg6_1, 2, 12)
    select_1 = torch.ops.aten.select.int(arg6_1, 2, 11)
    select_2 = torch.ops.aten.select.int(arg6_1, 2, 13)
    add = torch.ops.aten.add.Tensor(select_2, select_1);  select_2 = None
    sub = torch.ops.aten.sub.Tensor(select, select_1);  select = select_1 = None
    select_3 = torch.ops.aten.select.int(view_5, 2, 3)
    sigmoid = torch.ops.aten.sigmoid.default(select_3);  select_3 = None
    mul = torch.ops.aten.mul.Tensor(sub, sigmoid);  sub = sigmoid = None
    add_1 = torch.ops.aten.add.Tensor(add, mul);  add = mul = None
    slice_1 = torch.ops.aten.slice.Tensor(view_5, 2, 0, 3)
    _softmax = torch.ops.aten._softmax.default(slice_1, -1, False);  slice_1 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(add_1, 2);  add_1 = None
    slice_2 = torch.ops.aten.slice.Tensor(view_5, 2, 4, 9223372036854775807);  view_5 = None
    tanh = torch.ops.aten.tanh.default(slice_2);  slice_2 = None
    cat_2 = torch.ops.aten.cat.default([_softmax, unsqueeze_1, tanh], 2);  _softmax = unsqueeze_1 = tanh = None
    view_6 = torch.ops.aten.view.default(cat, [24, 104]);  cat = None
    _param_constant8 = self._param_constant8
    t_4 = torch.ops.aten.t.default(_param_constant8);  _param_constant8 = None
    _param_constant9 = self._param_constant9
    addmm_4 = torch.ops.aten.addmm.default(_param_constant9, view_6, t_4);  _param_constant9 = view_6 = t_4 = None
    view_7 = torch.ops.aten.view.default(addmm_4, [1, 24, 48]);  addmm_4 = None
    silu_3 = torch.ops.aten.silu.default(view_7);  view_7 = None
    view_8 = torch.ops.aten.view.default(silu_3, [24, 48]);  silu_3 = None
    _param_constant10 = self._param_constant10
    t_5 = torch.ops.aten.t.default(_param_constant10);  _param_constant10 = None
    _param_constant11 = self._param_constant11
    addmm_5 = torch.ops.aten.addmm.default(_param_constant11, view_8, t_5);  _param_constant11 = view_8 = t_5 = None
    view_9 = torch.ops.aten.view.default(addmm_5, [1, 24, 24]);  addmm_5 = None
    silu_4 = torch.ops.aten.silu.default(view_9);  view_9 = None
    view_10 = torch.ops.aten.view.default(silu_4, [24, 24]);  silu_4 = None
    _param_constant12 = self._param_constant12
    t_6 = torch.ops.aten.t.default(_param_constant12);  _param_constant12 = None
    _param_constant13 = self._param_constant13
    addmm_6 = torch.ops.aten.addmm.default(_param_constant13, view_10, t_6);  _param_constant13 = view_10 = t_6 = None
    view_11 = torch.ops.aten.view.default(addmm_6, [1, 24, 1]);  addmm_6 = None
    squeeze = torch.ops.aten.squeeze.dim(view_11, -1);  view_11 = None
    cat_3 = torch.ops.aten.cat.default([silu_2, cat_2], 2);  silu_2 = None
    view_12 = torch.ops.aten.view.default(cat_3, [24, 38]);  cat_3 = None
    _param_constant14 = self._param_constant14
    t_7 = torch.ops.aten.t.default(_param_constant14);  _param_constant14 = None
    _param_constant15 = self._param_constant15
    addmm_7 = torch.ops.aten.addmm.default(_param_constant15, view_12, t_7);  _param_constant15 = view_12 = t_7 = None
    view_13 = torch.ops.aten.view.default(addmm_7, [1, 24, 24]);  addmm_7 = None
    silu_5 = torch.ops.aten.silu.default(view_13);  view_13 = None
    view_14 = torch.ops.aten.view.default(silu_5, [24, 24]);  silu_5 = None
    _param_constant16 = self._param_constant16
    t_8 = torch.ops.aten.t.default(_param_constant16);  _param_constant16 = None
    _param_constant17 = self._param_constant17
    addmm_8 = torch.ops.aten.addmm.default(_param_constant17, view_14, t_8);  _param_constant17 = view_14 = t_8 = None
    view_15 = torch.ops.aten.view.default(addmm_8, [1, 24, 1]);  addmm_8 = None
    squeeze_1 = torch.ops.aten.squeeze.dim(view_15, -1);  view_15 = None
    div = torch.ops.aten.div.Tensor(squeeze, 3);  squeeze = None
    tanh_1 = torch.ops.aten.tanh.default(div);  div = None
    mul_1 = torch.ops.aten.mul.Tensor(tanh_1, 3);  tanh_1 = None
    add_2 = torch.ops.aten.add.Tensor(arg2_1, mul_1);  arg2_1 = mul_1 = None
    _tensor_constant0 = self._tensor_constant0
    mul_2 = torch.ops.aten.mul.Tensor(_tensor_constant0, 1.5);  _tensor_constant0 = None
    div_1 = torch.ops.aten.div.Tensor(squeeze_1, 1.5);  squeeze_1 = None
    tanh_2 = torch.ops.aten.tanh.default(div_1);  div_1 = None
    mul_3 = torch.ops.aten.mul.Tensor(mul_2, tanh_2);  mul_2 = tanh_2 = None
    add_3 = torch.ops.aten.add.Tensor(add_2, mul_3);  add_2 = mul_3 = None
    bitwise_not = torch.ops.aten.bitwise_not.default(arg4_1);  arg4_1 = None
    masked_fill = torch.ops.aten.masked_fill.Scalar(add_3, bitwise_not, -1000000000.0);  add_3 = bitwise_not = None
    _softmax_1 = torch.ops.aten._softmax.default(masked_fill, 1, False);  masked_fill = None
    argmax = torch.ops.aten.argmax.default(_softmax_1, 1, True)
    gather = torch.ops.aten.gather.default(arg3_1, 1, argmax);  arg3_1 = argmax = None
    view_16 = torch.ops.aten.view.default(gather, [1]);  gather = None
    topk = torch.ops.aten.topk.default(_softmax_1, 2, 1)
    getitem = topk[0]
    getitem_1 = topk[1];  topk = getitem_1 = None
    select_4 = torch.ops.aten.select.int(getitem, 1, 0)
    select_5 = torch.ops.aten.select.int(getitem, 1, 1);  getitem = None
    sub_1 = torch.ops.aten.sub.Tensor(select_4, select_5);  select_4 = select_5 = None
    clamp_min = torch.ops.aten.clamp_min.default(_softmax_1, 1e-20)
    log = torch.ops.aten.log.default(clamp_min);  clamp_min = None
    mul_4 = torch.ops.aten.mul.Tensor(_softmax_1, log);  log = None
    sum_1 = torch.ops.aten.sum.dim_IntList(mul_4, [1]);  mul_4 = None
    neg = torch.ops.aten.neg.default(sum_1);  sum_1 = None
    div_2 = torch.ops.aten.div.Tensor(neg, 4.0);  neg = None
    max_1 = torch.ops.aten.max.dim(_softmax_1, 1)
    getitem_2 = max_1[0]
    getitem_3 = max_1[1];  max_1 = getitem_3 = None
    ne = torch.ops.aten.ne.Tensor(view_16, arg5_1);  arg5_1 = None
    _to_copy = torch.ops.aten._to_copy.default(ne, dtype = torch.float32);  ne = None
    stack = torch.ops.aten.stack.default([sub_1, div_2, getitem_2, _to_copy], 1);  sub_1 = div_2 = getitem_2 = _to_copy = None
    cat_4 = torch.ops.aten.cat.default([arg1_1, stack], 1);  arg1_1 = stack = None
    topk_1 = torch.ops.aten.topk.default(_softmax_1, 2, 1);  _softmax_1 = None
    getitem_4 = topk_1[0];  getitem_4 = None
    getitem_5 = topk_1[1];  topk_1 = None
    select_6 = torch.ops.aten.select.int(cat_2, 2, 3)
    gather_1 = torch.ops.aten.gather.default(select_6, 1, getitem_5);  select_6 = None
    select_7 = torch.ops.aten.select.int(gather_1, 1, 0)
    select_8 = torch.ops.aten.select.int(gather_1, 1, 1);  gather_1 = None
    sub_2 = torch.ops.aten.sub.Tensor(select_7, select_8);  select_7 = select_8 = None
    abs_1 = torch.ops.aten.abs.default(sub_2);  sub_2 = None
    select_9 = torch.ops.aten.select.int(cat_2, 2, 2);  cat_2 = None
    gather_2 = torch.ops.aten.gather.default(select_9, 1, getitem_5);  select_9 = getitem_5 = None
    select_10 = torch.ops.aten.select.int(gather_2, 1, 0);  gather_2 = None
    sub_3 = torch.ops.aten.sub.Tensor(select_10, 0.5);  select_10 = None
    abs_2 = torch.ops.aten.abs.default(sub_3);  sub_3 = None
    select_11 = torch.ops.aten.select.int(arg6_1, 1, 0);  arg6_1 = None
    select_12 = torch.ops.aten.select.int(select_11, 1, 17);  select_11 = None
    mul_5 = torch.ops.aten.mul.Tensor(select_12, 0.017);  select_12 = None
    mul_6 = torch.ops.aten.mul.Tensor(abs_1, 0.012);  abs_1 = None
    add_4 = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
    lt = torch.ops.aten.lt.Scalar(abs_2, 0.15);  abs_2 = None
    mul_7 = torch.ops.aten.mul.Tensor(lt, 0.006);  lt = None
    add_5 = torch.ops.aten.add.Tensor(add_4, mul_7);  add_4 = mul_7 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(add_5, 1);  add_5 = None
    cat_5 = torch.ops.aten.cat.default([cat_4, unsqueeze_2], 1);  cat_4 = unsqueeze_2 = None
    slice_3 = torch.ops.aten.slice.Tensor(cat_5, 1, 0, 33)
    _param_constant18 = self._param_constant18
    t_9 = torch.ops.aten.t.default(_param_constant18);  _param_constant18 = None
    _param_constant19 = self._param_constant19
    addmm_9 = torch.ops.aten.addmm.default(_param_constant19, slice_3, t_9);  _param_constant19 = slice_3 = t_9 = None
    silu_6 = torch.ops.aten.silu.default(addmm_9);  addmm_9 = None
    _param_constant20 = self._param_constant20
    t_10 = torch.ops.aten.t.default(_param_constant20);  _param_constant20 = None
    _param_constant21 = self._param_constant21
    addmm_10 = torch.ops.aten.addmm.default(_param_constant21, silu_6, t_10);  _param_constant21 = silu_6 = t_10 = None
    silu_7 = torch.ops.aten.silu.default(addmm_10);  addmm_10 = None
    _param_constant22 = self._param_constant22
    t_11 = torch.ops.aten.t.default(_param_constant22);  _param_constant22 = None
    _param_constant23 = self._param_constant23
    addmm_11 = torch.ops.aten.addmm.default(_param_constant23, silu_7, t_11);  _param_constant23 = silu_7 = t_11 = None
    slice_4 = torch.ops.aten.slice.Tensor(addmm_11, 1, 0, 1)
    slice_5 = torch.ops.aten.slice.Tensor(cat_5, 1, 33, 9223372036854775807);  cat_5 = None
    add_6 = torch.ops.aten.add.Tensor(slice_4, slice_5);  slice_4 = slice_5 = None
    slice_6 = torch.ops.aten.slice.Tensor(addmm_11, 1, 1, 9223372036854775807);  addmm_11 = None
    cat_6 = torch.ops.aten.cat.default([add_6, slice_6], 1);  add_6 = slice_6 = None
    select_13 = torch.ops.aten.select.int(cat_6, 1, 0)
    select_14 = torch.ops.aten.select.int(cat_6, 1, 1)
    sigmoid_1 = torch.ops.aten.sigmoid.default(select_14);  select_14 = None
    mul_8 = torch.ops.aten.mul.Tensor(sigmoid_1, 0.23);  sigmoid_1 = None
    add_7 = torch.ops.aten.add.Tensor(select_13, mul_8);  select_13 = mul_8 = None
    select_15 = torch.ops.aten.select.int(cat_6, 1, 2)
    sigmoid_2 = torch.ops.aten.sigmoid.default(select_15);  select_15 = None
    mul_9 = torch.ops.aten.mul.Tensor(sigmoid_2, 0.17);  sigmoid_2 = None
    add_8 = torch.ops.aten.add.Tensor(add_7, mul_9);  add_7 = mul_9 = None
    select_16 = torch.ops.aten.select.int(cat_6, 1, 3);  cat_6 = None
    tanh_3 = torch.ops.aten.tanh.default(select_16);  select_16 = None
    mul_10 = torch.ops.aten.mul.Tensor(tanh_3, 0.16);  tanh_3 = None
    add_9 = torch.ops.aten.add.Tensor(add_8, mul_10);  add_8 = mul_10 = None
    return (view_16, add_9)
