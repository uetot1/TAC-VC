"""Actual P entropy path for pinned VNVC; transforms and weights stay unchanged."""


def validate_qstep(value):
    import math
    if type(value) not in (int, float) or not math.isfinite(value) or not .25 <= value <= 4:
        raise ValueError('Residual qstep must be finite and within [0.25, 4]')
    return float(value)


def encode_p(net, x, ref_frame, ref_feature, residual_qstep=1.):
    import torch
    residual_qstep = validate_qstep(residual_qstep)
    motion_reference = net.feature_adaptor_I_1(ref_frame) if ref_feature is None else ref_feature
    mv_y = net.mv_encoder(torch.cat((x,motion_reference),dim=1))
    mv_z_hat = net.quant(net.mv_prior_encoder(mv_y))
    mv_scales,mv_means = net.mv_prior_decoder(mv_z_hat).chunk(2,1)
    mv_q = net.quant(mv_y-mv_means)
    contexts = net.motion_compensation(ref_frame,motion_reference,net.mv_decoder(mv_q+mv_means))[:3]
    y = net.res_encoder(x,*contexts)
    z_hat = net.quant(net.res_prior_encoder(y))
    hyper = net.res_prior_decoder(z_hat)
    temporal = net.temporal_prior_encoder(*contexts)
    scales,means = net.res_entropy_parameter(torch.cat((temporal,hyper),dim=1)).chunk(2,1)
    y_q = net.quant(y-means) if residual_qstep == 1 else net.quant((y-means)/residual_qstep)
    residual = y_q if residual_qstep == 1 else y_q*residual_qstep
    feature = net.res_decoder(residual+means,*contexts)
    image = net.recon_generation_net(feature)
    net.entropy_coder.reset_encoder()
    net.bit_estimator_z_mv.encode(mv_z_hat)
    net.gaussian_encoder.encode(mv_q,mv_scales)
    net.bit_estimator_z.encode(z_hat)
    net.gaussian_encoder.encode(y_q,scales if residual_qstep == 1 else scales/residual_qstep)
    stream = net.entropy_coder.flush_encoder()
    assert mv_z_hat.shape[-2:] == z_hat.shape[-2:]
    return stream,tuple(z_hat.shape[-2:]),image,feature


def decode_p(net, stream, shape, ref_frame, ref_feature, residual_qstep=1.):
    import torch
    residual_qstep = validate_qstep(residual_qstep)
    device = ref_frame.device
    net.entropy_coder.set_stream(stream)
    mv_z_hat = net.bit_estimator_z_mv.decode_stream(shape).to(device)
    mv_scales,mv_means = net.mv_prior_decoder(mv_z_hat).chunk(2,1)
    mv_q = net.gaussian_encoder.decode_stream(mv_scales).to(device)
    motion_reference = net.feature_adaptor_I_1(ref_frame) if ref_feature is None else ref_feature
    contexts = net.motion_compensation(ref_frame,motion_reference,net.mv_decoder(mv_q+mv_means))[:3]
    z_hat = net.bit_estimator_z.decode_stream(shape).to(device)
    hyper = net.res_prior_decoder(z_hat)
    temporal = net.temporal_prior_encoder(*contexts)
    scales,means = net.res_entropy_parameter(torch.cat((temporal,hyper),dim=1)).chunk(2,1)
    y_q = net.gaussian_encoder.decode_stream(scales if residual_qstep == 1 else scales/residual_qstep).to(device)
    residual = y_q if residual_qstep == 1 else y_q*residual_qstep
    feature = net.res_decoder(residual+means,*contexts)
    return net.recon_generation_net(feature),feature
