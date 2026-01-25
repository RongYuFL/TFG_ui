@echo off
REM Windows version of prepare.sh
REM Downloads face-parsing model and 3DMM model files

echo Downloading face-parsing model...
if not exist "data_utils\face_parsing" mkdir "data_utils\face_parsing"
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_parsing/79999_iter.pth?raw=true' -OutFile 'data_utils\face_parsing\79999_iter.pth'"

echo Creating 3DMM directory...
if not exist "data_utils\face_tracking\3DMM" mkdir "data_utils\face_tracking\3DMM"

echo Downloading 3DMM model files...
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/exp_info.npy?raw=true' -OutFile 'data_utils\face_tracking\3DMM\exp_info.npy'"
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/keys_info.npy?raw=true' -OutFile 'data_utils\face_tracking\3DMM\keys_info.npy'"
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/sub_mesh.obj?raw=true' -OutFile 'data_utils\face_tracking\3DMM\sub_mesh.obj'"
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/topology_info.npy?raw=true' -OutFile 'data_utils\face_tracking\3DMM\topology_info.npy'"

echo Preparation complete!
pause
