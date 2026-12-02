ARG BASE_IMAGE=kernelbench-harbor:native-base
FROM ${BASE_IMAGE}
COPY rsi_bridge/native_skillopt/kernel_static_checker.py /opt/kernelbench/repo/src/kernelbench/kernel_static_checker.py
