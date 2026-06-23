# -- coding: utf-8 --

import sys
import platform
import threading
import os
from ctypes import *
import numpy as np
import cv2
from ultralytics import YOLO

currentsystem = platform.system()
if currentsystem == 'Windows':
    sys.path.append(os.getenv('MVCAM_COMMON_RUNENV') + "/Samples/Python/MvImport")
else:
    # Demo 目录:  "/opt/xxx/Samples/平台/OpenCV/ZZ/ ")   python接口目录： "/opt/xxx/Samples/平台/Python/MvImport"
    sys.path.append("./../../../Python/MvImport")


from MvCameraControl_class import *
g_bExit = False

# 兼容Python 2.x和3.x的输入处理
if sys.version_info[0] < 3: 
    # Python 2.x
    input_func = raw_input
else: 
    # Python 3.x
    input_func = input


def IsHBPixelFormat(enPixelType = 0):
    if enPixelType in (PixelType_Gvsp_HB_Mono8, \
                        PixelType_Gvsp_HB_Mono10,\
                        PixelType_Gvsp_HB_Mono10_Packed,\
                        PixelType_Gvsp_HB_Mono12,\
                        PixelType_Gvsp_HB_Mono12_Packed,\
                        PixelType_Gvsp_HB_Mono16,\
                        PixelType_Gvsp_HB_RGB8_Packed,\
                        PixelType_Gvsp_HB_BGR8_Packed,\
                        PixelType_Gvsp_HB_RGBA8_Packed,\
                        PixelType_Gvsp_HB_BGRA8_Packed,\
                        PixelType_Gvsp_HB_RGB16_Packed,\
                        PixelType_Gvsp_HB_BGR16_Packed,\
                        PixelType_Gvsp_HB_RGBA16_Packed,\
                        PixelType_Gvsp_HB_BGRA16_Packed,\
                        PixelType_Gvsp_HB_YUV422_Packed,\
                        PixelType_Gvsp_HB_YUV422_YUYV_Packed,\
                        PixelType_Gvsp_HB_BayerGR8,\
                        PixelType_Gvsp_HB_BayerRG8,\
                        PixelType_Gvsp_HB_BayerGB8,\
                        PixelType_Gvsp_HB_BayerBG8,\
                        PixelType_Gvsp_HB_BayerRBGG8,\
                        PixelType_Gvsp_HB_BayerGB10,\
                        PixelType_Gvsp_HB_BayerGB10_Packed,\
                        PixelType_Gvsp_HB_BayerBG10,\
                        PixelType_Gvsp_HB_BayerBG10_Packed,\
                        PixelType_Gvsp_HB_BayerRG10,\
                        PixelType_Gvsp_HB_BayerRG10_Packed,\
                        PixelType_Gvsp_HB_BayerGR10,\
                        PixelType_Gvsp_HB_BayerGR10_Packed,\
                        PixelType_Gvsp_HB_BayerGB12,\
                        PixelType_Gvsp_HB_BayerGB12_Packed,\
                        PixelType_Gvsp_HB_BayerBG12,\
                        PixelType_Gvsp_HB_BayerBG12_Packed,\
                        PixelType_Gvsp_HB_BayerRG12,\
                        PixelType_Gvsp_HB_BayerRG12_Packed,\
                        PixelType_Gvsp_HB_BayerGR12,\
                        PixelType_Gvsp_HB_BayerGR12_Packed):
        return True
    else:
        return False
    

def IsMonoPixelFormat(enPixelType = 0):
    if enPixelType in (PixelType_Gvsp_Mono8, \
                        PixelType_Gvsp_Mono10, \
                        PixelType_Gvsp_Mono10_Packed, \
                        PixelType_Gvsp_Mono12, \
                        PixelType_Gvsp_Mono12_Packed, \
                        PixelType_Gvsp_Mono14, \
                        PixelType_Gvsp_Mono16):
        return True
    else:
        return False

# 为线程定义一个函数

def frame_to_numpy_bgr(cam, stOutFrame):
    """Convert frame to numpy array (HxWx3 BGR)"""
    width = stOutFrame.stFrameInfo.nWidth
    height = stOutFrame.stFrameInfo.nHeight
    src_type = stOutFrame.stFrameInfo.enPixelType
    stConvert = MV_CC_PIXEL_CONVERT_PARAM_EX()
    memset(byref(stConvert), 0, sizeof(stConvert))
    if IsHBPixelFormat(src_type):
        stDecode = MV_CC_HB_DECODE_PARAM()
        dbuf = (c_ubyte * (width * height * 3))()
        stDecode.pSrcBuf = stOutFrame.pBufAddr
        stDecode.nSrcLen = stOutFrame.stFrameInfo.nFrameLen
        stDecode.pDstBuf = dbuf
        stDecode.nDstBufSize = len(dbuf)
        if cam.MV_CC_HBDecode(stDecode) != 0:
            return None
        stConvert.pSrcData = stDecode.pDstBuf
        stConvert.nSrcDataLen = stDecode.nDstBufLen
        stConvert.enSrcPixelType = stDecode.enDstPixelType
    else:
        stConvert.pSrcData = stOutFrame.pBufAddr
        stConvert.nSrcDataLen = stOutFrame.stFrameInfo.nFrameLen
        stConvert.enSrcPixelType = src_type
    bMono = IsMonoPixelFormat(stConvert.enSrcPixelType)
    dst_len = (width * height) if bMono else (width * height * 3)
    dst_type = PixelType_Gvsp_Mono8 if bMono else PixelType_Gvsp_BGR8_Packed
    dst_buf = (c_ubyte * dst_len)()
    stConvert.nWidth = width
    stConvert.nHeight = height
    stConvert.enDstPixelType = dst_type
    stConvert.pDstBuffer = dst_buf
    stConvert.nDstBufferSize = dst_len
    if cam.MV_CC_ConvertPixelTypeEx(stConvert) != 0:
        return None
    if bMono:
        gray = np.frombuffer(dst_buf, dtype=np.uint8, count=dst_len).reshape(height, width)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        return np.frombuffer(dst_buf, dtype=np.uint8, count=dst_len).reshape(height, width, 3)

def draw_predictions(frame, results):
    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            label = f"{result.names[int(box.cls[0])]} {conf:.2f}"
            coord = f"({x1},{y1}) ({x2},{y2})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw + 4, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            cv2.putText(frame, coord, (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

if __name__ == "__main__":
    MvCamera.MV_CC_Initialize()
    deviceList = MV_CC_DEVICE_INFO_LIST()
    tlayerType = (MV_GIGE_DEVICE | MV_USB_DEVICE)
    ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
    if ret != 0:
        print("enum fail ret[0x%x]" % ret); sys.exit()
    if deviceList.nDeviceNum == 0:
        print("no device"); sys.exit()
    print("Found %d devices" % deviceList.nDeviceNum)
    auto_idx = -1
    for i in range(deviceList.nDeviceNum):
        dev = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
        if dev.nTLayerType == MV_GIGE_DEVICE:
            mn = ''.join(chr(c) for c in dev.SpecialInfo.stGigEInfo.chModelName if c != 0)
            sn = ''.join(chr(c) for c in dev.SpecialInfo.stGigEInfo.chSerialNumber if c != 0)
            ip = dev.SpecialInfo.stGigEInfo.nCurrentIp
            ip_str = "%d.%d.%d.%d" % ((ip>>24)&0xFF,(ip>>16)&0xFF,(ip>>8)&0xFF,ip&0xFF)
            print("  [%d] GigE: %s S/N: %s IP: %s" % (i, mn, sn, ip_str))
            if "MV-CA050" in mn:
                auto_idx = i
        elif dev.nTLayerType == MV_USB_DEVICE:
            mn = ''.join(chr(c) for c in dev.SpecialInfo.stUsb3VInfo.chModelName if c != 0)
            print("  [%d] U3V: %s" % (i, mn))
    if auto_idx == -1:
        auto_idx = 0
    ch = input("connect device [%d]: " % auto_idx).strip()
    ch = int(ch) if ch else auto_idx
    cam = MvCamera()
    stDev = cast(deviceList.pDeviceInfo[ch], POINTER(MV_CC_DEVICE_INFO)).contents
    ret = cam.MV_CC_CreateHandle(stDev)
    if ret != 0:
        print("create handle fail ret[0x%x]" % ret); sys.exit()
    ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
    if ret != 0:
        print("open device fail ret[0x%x]" % ret); sys.exit()
    if stDev.nTLayerType == MV_GIGE_DEVICE:
        ps = cam.MV_CC_GetOptimalPacketSize()
        if int(ps) > 0:
            ret = cam.MV_CC_SetIntValue("GevSCPSPacketSize", ps)
            if ret != 0:
                print("Warning: Set Packet Size fail ret[0x%x]" % ret)
    ret = cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
    if ret != 0:
        print("set trigger off fail ret[0x%x]" % ret); sys.exit()
    print("Loading YOLO11n model...")
    model = YOLO("yolo11n.pt")
    print("Model loaded")
    ret = cam.MV_CC_StartGrabbing()
    if ret != 0:
        print("start grabbing fail ret[0x%x]" % ret); sys.exit()
    print("Grabbing. [q] quit [s] save")
    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))
    fps_c = 0; fps_t = cv2.getTickCount(); fps = 0.0; fn = 0
    cv2.namedWindow("Camera YOLO Detection", cv2.WINDOW_NORMAL)
    while True:
        ret = cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
        if ret != 0 or not stOutFrame.pBufAddr:
            continue
        try:
            bgr = frame_to_numpy_bgr(cam, stOutFrame)
            if bgr is None:
                continue
            fn += 1
            results = model(bgr, verbose=False)
            draw_predictions(bgr, results)
            fps_c += 1
            if fps_c >= 15:
                n = cv2.getTickCount()
                fps = cv2.getTickFrequency() / (n - fps_t) * fps_c
                fps_t = n; fps_c = 0
            cv2.putText(bgr, "FPS: %.1f" % fps, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.putText(bgr, "Frame: %d" % fn, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
            cv2.imshow("Camera YOLO Detection", bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                import time
                cv2.imwrite("capture_%d.jpg" % int(time.time()), bgr)
                print("saved")
        finally:
            cam.MV_CC_FreeImageBuffer(stOutFrame)
    cv2.destroyAllWindows()
    cam.MV_CC_StopGrabbing()
    cam.MV_CC_CloseDevice()
    cam.MV_CC_DestroyHandle()
    MvCamera.MV_CC_Finalize()
    print("Done")
