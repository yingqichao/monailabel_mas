FROM projectmonai/monailabel:latest

# Download the radiology app
# RUN monailabel apps --download --name radiology --output /opt/monai/apps
# RUN monailabel datasets --download --name Task09_Spleen --output /opt/monai/datasets

COPY ./datasets/Task09_Spleen /opt/monai/datasets/Task09_Spleen
COPY ./apps/radiology /opt/monai/apps/radiology

# Set the working directory
WORKDIR /opt/monai

# Set the entrypoint to start the MONAILabel server
ENTRYPOINT ["monailabel", "start_server", "--app", "apps/radiology", "--studies", "datasets/Task09_Spleen/imagesTr", "--conf", "models", "segmentation_spleen"]