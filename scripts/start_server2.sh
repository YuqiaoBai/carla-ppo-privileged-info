#!/bin/bash

export CARLA_ROOT=/home/g/CARLA_0.9.10.1

# 在gpu0上运行carla的命令
SDL_HINT_CUDA_DEVICE=0 ${CARLA_ROOT}/CarlaUE4.sh -carla-world-port=8020 -quality-level=Epic -resx=800 -resy=600 -opengl

# 在gpu1上离屏运行carla的命令，注意：离屏模式要比正常模式占用的显存更多，原因是离屏模式要将渲染的内容存储在显存上，而正常模式是存储在显示器上
#  DISPLAY= SDL_HINT_CUDA_DEVICE=1 ${CARLA_ROOT}/CarlaUE4.sh -carla-world-port=8020 -quality-level=Epic -resx=800 -resy=600 -opengl

# SDL_HINT_CUDA_DEVICE用于选择运行carla的gpu
# SDL_VIDEODRIVER=offscreen为离屏显示
# 问题是当去除SDL_VIDEODRIVER=offscreen后，SDL_HINT_CUDA_DEVICE无论选择什么都是在gpu0上运行
# SDL_VIDEODRIVER=offscreen SDL_HINT_CUDA_DEVICE=0 ${CARLA_ROOT}/CarlaUE4.sh -carla-world-port=8010 -quality-level=Epic -resx=800 -resy=600 -opengl

# 指定carla的运行gpu
# 问题是无论gpu0还是gpu1都无法显示
# CUDA_VISIBLE_DEVICES=0 DISPLAY= ${CARLA_ROOT}/CarlaUE4.sh -carla-world-port=8010 -quality-level=Epic -resx=800 -resy=600 -opengl

# opengl和vulkan都是图形渲染工具，carla默认使用的是vulkan，使用-opengl则强制使用opengl
# 无渲染模式：-RenderOffScreen
# 要同时开启多个carla服务器，不可以在同一脚本中开启，必须同时打开多个脚本
# 开启离屏模式和不开启离屏模式，在gpu的显存上面有100MB的差距
