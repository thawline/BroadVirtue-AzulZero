"""Single-position PyTorch graph. Generated from the frozen BroadVirtue agent."""
import torch
from torch import device
def forward(self, x_1, valid_1, base_1):
    view = torch.ops.aten.view.default(x_1, [6, 146])
    _param_constant0 = self._param_constant0
    t = torch.ops.aten.t.default(_param_constant0);  _param_constant0 = None
    _param_constant1 = self._param_constant1
    addmm = torch.ops.aten.addmm.default(_param_constant1, view, t);  _param_constant1 = view = t = None
    view_1 = torch.ops.aten.view.default(addmm, [1, 6, 96]);  addmm = None
    silu = torch.ops.aten.silu.default(view_1);  view_1 = None
    view_2 = torch.ops.aten.view.default(silu, [6, 96]);  silu = None
    _param_constant2 = self._param_constant2
    t_1 = torch.ops.aten.t.default(_param_constant2);  _param_constant2 = None
    _param_constant3 = self._param_constant3
    addmm_1 = torch.ops.aten.addmm.default(_param_constant3, view_2, t_1);  _param_constant3 = view_2 = t_1 = None
    view_3 = torch.ops.aten.view.default(addmm_1, [1, 6, 48]);  addmm_1 = None
    silu_1 = torch.ops.aten.silu.default(view_3);  view_3 = None
    view_4 = torch.ops.aten.view.default(silu_1, [6, 48])
    _param_constant4 = self._param_constant4
    t_2 = torch.ops.aten.t.default(_param_constant4);  _param_constant4 = None
    _param_constant5 = self._param_constant5
    addmm_2 = torch.ops.aten.addmm.default(_param_constant5, view_4, t_2);  _param_constant5 = view_4 = t_2 = None
    view_5 = torch.ops.aten.view.default(addmm_2, [1, 6, 9]);  addmm_2 = None
    slice_1 = torch.ops.aten.slice.Tensor(view_5, 2, 0, 6)
    sigmoid = torch.ops.aten.sigmoid.default(slice_1);  slice_1 = None
    slice_2 = torch.ops.aten.slice.Tensor(view_5, 2, 6, 9223372036854775807);  view_5 = None
    _softmax = torch.ops.aten._softmax.default(slice_2, 2, False);  slice_2 = None
    cat = torch.ops.aten.cat.default([sigmoid, _softmax], 2);  sigmoid = _softmax = None
    slice_3 = torch.ops.aten.slice.Tensor(x_1, 2, -6, 9223372036854775807);  x_1 = None
    cat_1 = torch.ops.aten.cat.default([silu_1, cat, slice_3], 2);  silu_1 = cat = slice_3 = None
    view_6 = torch.ops.aten.view.default(cat_1, [6, 63]);  cat_1 = None
    _param_constant6 = self._param_constant6
    t_3 = torch.ops.aten.t.default(_param_constant6);  _param_constant6 = None
    _param_constant7 = self._param_constant7
    addmm_3 = torch.ops.aten.addmm.default(_param_constant7, view_6, t_3);  _param_constant7 = view_6 = t_3 = None
    view_7 = torch.ops.aten.view.default(addmm_3, [1, 6, 32]);  addmm_3 = None
    silu_2 = torch.ops.aten.silu.default(view_7);  view_7 = None
    view_8 = torch.ops.aten.view.default(silu_2, [6, 32]);  silu_2 = None
    _param_constant8 = self._param_constant8
    t_4 = torch.ops.aten.t.default(_param_constant8);  _param_constant8 = None
    _param_constant9 = self._param_constant9
    addmm_4 = torch.ops.aten.addmm.default(_param_constant9, view_8, t_4);  _param_constant9 = view_8 = t_4 = None
    view_9 = torch.ops.aten.view.default(addmm_4, [1, 6, 1]);  addmm_4 = None
    squeeze = torch.ops.aten.squeeze.dim(view_9, -1);  view_9 = None
    mul = torch.ops.aten.mul.Tensor(squeeze, 0.5);  squeeze = None
    tanh = torch.ops.aten.tanh.default(mul);  mul = None
    mul_1 = torch.ops.aten.mul.Tensor(tanh, 2);  tanh = None
    add = torch.ops.aten.add.Tensor(base_1, mul_1);  base_1 = mul_1 = None
    bitwise_not = torch.ops.aten.bitwise_not.default(valid_1);  valid_1 = None
    masked_fill = torch.ops.aten.masked_fill.Scalar(add, bitwise_not, -1000000000.0);  add = bitwise_not = None
    return masked_fill
