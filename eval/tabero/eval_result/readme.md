字段	含义
squeeze_pred    由下发的左右指力算出的挤压力，2·min(|fL_z|, |fR_z|)
squeeze_meas    接触传感器挤压力，经 EMA 滤波（alpha=0.2）
ap_pred / ap_meas   加持力模长，预测对传感器
fL_mag_pred / fR_mag_pred   下发的左右指 3D 力的模长
fL_mag_meas / fR_mag_meas   传感器左右指 3D 力的模长


加持力是两指作用在物体上、没有被左右对消掉的那部分合力。ap_pred 和 ap_meas 是这股合力的大小：一个来自模型下发的力，一个来自接触传感器。