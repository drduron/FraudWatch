FROM public.ecr.aws/lambda/python:3.12

RUN dnf install -y libgomp && dnf clean all

RUN python -m pip install --no-cache-dir \
    numpy==2.4.6 \
    pandas==3.1.1 \
    pyarrow==26.0.1 \
    scipy==1.17.1 \
    scikit-learn==1.9.1 \
    lightgbm==4.7.0

COPY lambda_function.py ${LAMBDA_TASK_ROOT}/
COPY modelling/data.py modelling/features.py modelling/models.py modelling/streaming_features.py ${LAMBDA_TASK_ROOT}/modelling/
COPY modelling/artifacts/lightgbm/ ${LAMBDA_TASK_ROOT}/modelling/artifacts/lightgbm/
COPY modelling/artifacts/job_buying_power.pkl ${LAMBDA_TASK_ROOT}/modelling/artifacts/
COPY agent/calibration.py agent/cases.py agent/explain.py agent/reasons.py agent/settings.py ${LAMBDA_TASK_ROOT}/agent/

# LightGBM's text model stores byte offsets that are invalidated by CRLF conversion.
RUN python -c "from pathlib import Path; p = Path('/var/task/modelling/artifacts/lightgbm/model.txt'); p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))"

CMD ["lambda_function.lambda_handler"]