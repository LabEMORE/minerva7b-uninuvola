FROM quay.io/uninuvola/base:main

# DO NOT EDIT USER VALUE
USER root

## -- ADD YOUR CODE HERE !! -- ##

# Tutto sta in /opt/minerva: la home (/home/jovyan) viene coperta dal volume
# personale all'avvio, quindi ciò che si mette lì nell'immagine non si vede.
# torch 2.5.1 usa CUDA 12.4, compatibile con il driver 550 della GPU di UniNuvola:
# le versioni recenti con CUDA 13 su quel driver non vedono la GPU.
COPY requirements.txt /opt/minerva/requirements.txt
RUN python3 -m venv /opt/minerva/venv && \
    /opt/minerva/venv/bin/pip install --no-cache-dir -r /opt/minerva/requirements.txt

COPY minerva.py minerva.ipynb README.md LICENSE NOTICE /opt/minerva/
COPY minerva minerva-scarica /usr/local/bin/
RUN chmod 755 /usr/local/bin/minerva /usr/local/bin/minerva-scarica && \
    chmod -R a+rX /opt/minerva && \
    echo /opt/minerva > "$(/opt/minerva/venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/minerva.pth" && \
    /opt/minerva/venv/bin/python -m ipykernel install --prefix=/usr/local --name minerva --display-name "Minerva 7B" && \
    /opt/minerva/venv/bin/python -c "import minerva, torch; assert torch.version.cuda == '12.4', torch.version.cuda"

## --------------------------- ##

# DO NOT EDIT USER VALUE
USER jovyan
