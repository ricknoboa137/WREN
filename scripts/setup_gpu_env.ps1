# Build the conda env "wren" for training on a Windows NVIDIA GPU, with the package versions
# used for the paper, and check that TensorFlow sees the GPU.
# Usage (PowerShell): powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1 [-Anaconda C:\Users\me\anaconda3]
param([string]$Anaconda = "$env:USERPROFILE\anaconda3", [string]$Name = "wren")
$conda = Join-Path $Anaconda "Scripts\conda.exe"
& $conda create -y -n $Name -c conda-forge python=3.10 cudatoolkit=11.2 cudnn=8.1
$envdir = Join-Path $Anaconda "envs\$Name"
$py = Join-Path $envdir "python.exe"
& $py -m pip install numpy==1.23.5 pandas==2.3.1 scipy==1.9.3 scikit-learn==1.3.0 matplotlib==3.7.2 `
    PyYAML==6.0.2 rasterio==1.3.11 geopandas==1.0.1 pyogrio==0.11.0 shapely==2.1.1 pyproj==3.7.1 `
    requests==2.32.4 tensorflow==2.10.1
$env:PATH = "$envdir\Library\bin;$envdir;$env:PATH"
& $py -c "import tensorflow as tf; g = tf.config.list_physical_devices('GPU'); print('GPU:', g); raise SystemExit(0 if g else 1)"
