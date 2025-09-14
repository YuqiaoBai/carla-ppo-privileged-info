import carla

spawn_transforms = [
    # 左右走
    carla.Transform(location=carla.Location(x=162.308945, y=11.138428, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=342.787231, y=82.349503, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=321.573578, y=323.781342, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=387.841980, y=27.670761, z=0.328448),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=140.799713, y=290.054321, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=84.418083, y=16.595930, z=0.194630),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=82.749725, y=138.120880, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=260.867920, y=188.500854, z=0.197826),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=100.700394, y=-5.368215, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=346.828186, y=5.253892, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=380.133179, y=-6.094915, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=100.097984, y=62.939552, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=144.402023, y=52.633156, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=180.796570, y=191.679504, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=345.975525, y=5.883112, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=96.878426, y=70.347244, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=200.524323, y=191.254166, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=84.143143, y=50.135941, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=300.248535, y=50.128185, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=388.676996, y=101.592422, z=0.300971),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=150.856598, y=17.847738, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=180.359451, y=5.828309, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=342.148376, y=260.143097, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=320.058868, y=137.044214, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=185.580032, y=-5.853446, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=5.327190, y=170.525223, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=330.540833, y=-7.242413, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=104.464058, y=51.155930, z=0.202487),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-5.763899, y=65.043114, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=85.499664, y=35.418224, z=0.197318),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=170.085190, y=51.202045, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=250.946747, y=-5.360344, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=343.749512, y=251.309998, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=83.314636, y=200.990036, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=245.617294, y=125.215866, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=356.467072, y=322.620911, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=331.103821, y=262.718292, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=300.481079, y=334.593018, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=130.109406, y=6.520775, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=342.135132, y=31.353855, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=341.643677, y=-5.656879, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=125.992996, y=321.601440, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=146.646973, y=5.816528, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=250.046234, y=-6.574203, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=255.760315, y=204.577606, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=172.435913, y=204.552795, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=380.507690, y=333.373169, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=205.823471, y=124.446182, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=344.090179, y=133.831116, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    #左右走
    carla.Transform(location=carla.Location(x=329.469177, y=300.477356, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=150.293655, y=124.911591, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=174.268982, y=188.052808, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=343.269836, y=215.822128, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=180.914978, y=333.998423, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-6.065578, y=316.472473, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=399.563586, y=234.991119, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=400.748322, y=222.090698, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=97.039902, y=316.118042, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=82.058455, y=216.665039, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=60.604790, y=322.917969, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=296.029053, y=335.935553, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=207.299667, y=-5.039060, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=7.139555, y=80.387207, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=318.205536, y=7.162271, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=292.233582, y=209.185165, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=229.171509, y=186.201935, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=8.659877, y=277.703247, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=163.308945, y=25.138428, z=0.166550),
                        rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=343.787231, y=85.349503, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=321.573578, y=320.781342, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=174.799713, y=335.054321, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=84.749725, y=138.120880, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=73.700394, y=-7.368215, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=85.143143, y=70.135941, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=311.058868, y=138.544214, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=6.927190, y=188.525223, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=-6.763899, y=65.043114, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=140.992996, y=322.601440, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=361.507690, y=335.373169, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=256.796509, y=-7.309579, z=0.166550),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),

]
des_points = [
    carla.Location(x=162.308945, y=41.138428, z=0.166550),
    carla.Location(x=342.787231, y=150.349503, z=0.166550),
    carla.Location(x=250.573578, y=323.781342, z=0.166550),
    carla.Location(x=387.841980, y=70.670761, z=0.328448),
    carla.Location(x=190.799713, y=290.054321, z=0.166550),
    carla.Location(x=84.418083, y=55.595930, z=0.194630),
    carla.Location(x=82.749725, y=100.120880, z=0.166550),
    carla.Location(x=221.867920, y=188.500854, z=0.197826),
    carla.Location(x=30.700394, y=-5.368215, z=0.166550),
    carla.Location(x=380.828186, y=5.253892, z=0.166550),
    carla.Location(x=300.133179, y=-6.094915, z=0.166550),
    carla.Location(x=150.097984, y=62.439552, z=0.166550),
    carla.Location(x=104.402023, y=52.633156, z=0.166550),
    carla.Location(x=250.796570, y=190.979504, z=0.166550),
    carla.Location(x=380.975525, y=5.683112, z=0.166550),
    carla.Location(x=96.878426, y=116.347244, z=0.166550),
    carla.Location(x=130.524323, y=191.254166, z=0.166550),
    carla.Location(x=84.143143, y=100.135941, z=0.166550),
    carla.Location(x=250.248535, y=53.128185, z=0.166550),
    carla.Location(x=388.676996, y=150.592422, z=0.300971),
    carla.Location(x=150.856598, y=40.847738, z=0.166550),
    carla.Location(x=230.359451, y=5.828309, z=0.166550),
    carla.Location(x=342.148376, y=300.143097, z=0.166550),
    carla.Location(x=270.058868, y=137.044214, z=0.166550),
    carla.Location(x=150.580032, y=-5.853446, z=0.166550),
    carla.Location(x=5.327190, y=210.525223, z=0.166550),
    carla.Location(x=380.540833, y=-7.242413, z=0.166550),
    carla.Location(x=133.464058, y=51.155930, z=0.202487),
    carla.Location(x=-5.763899, y=100.043114, z=0.166550),
    carla.Location(x=85.499664, y=13.418224, z=0.197318),
    carla.Location(x=200.085190, y=51.202045, z=0.166550),
    carla.Location(x=306.946747, y=-5.360344, z=0.166550),
    carla.Location(x=343.749512, y=300.309998, z=0.166550),
    carla.Location(x=83.314636, y=250.990036, z=0.166550),
    carla.Location(x=290.617294, y=125.215866, z=0.166550),
    carla.Location(x=380.467072, y=322.620911, z=0.166550),
    carla.Location(x=331.103821, y=305.718292, z=0.166550),
    carla.Location(x=350.481079, y=334.593018, z=0.166550),
    carla.Location(x=105.109406, y=6.520775, z=0.166550),
    carla.Location(x=342.135132, y=13.353855, z=0.166550),
    carla.Location(x=300.643677, y=-5.656879, z=0.166550),
    carla.Location(x=145.992996, y=321.601440, z=0.166550),
    carla.Location(x=100.646973, y=5.816528, z=0.166550),
    carla.Location(x=200.046234, y=-6.574203, z=0.166550),
    carla.Location(x=300.760315, y=204.577606, z=0.166550),
    carla.Location(x=200.435913, y=204.552795, z=0.166550),
    carla.Location(x=350.507690, y=333.373169, z=0.166550),
    carla.Location(x=230.823471, y=124.446182, z=0.166550),
    carla.Location(x=344.090179, y=180.831116, z=0.166550),
    carla.Location(x=329.469177, y=270.477356, z=0.166550),
    carla.Location(x=108.293655, y=124.911591, z=0.166550),
    carla.Location(x=205.268982, y=188.052808, z=0.166550),
    carla.Location(x=343.269836, y=245.822128, z=0.166550),
    carla.Location(x=220.914978, y=333.998423, z=0.166550),
    carla.Location(x=-6.065578, y=260.472473, z=0.166550),
    carla.Location(x=399.563586, y=275.991119, z=0.166550),
    carla.Location(x=400.748322, y=170.090698, z=0.166550),
    carla.Location(x=97.039902, y=285.118042, z=0.166550),
    carla.Location(x=82.058455, y=250.665039, z=0.166550),
    carla.Location(x=30.604790, y=322.917969, z=0.166550),
    carla.Location(x=330.029053, y=335.935553, z=0.166550),
    carla.Location(x=250.299667, y=-5.039060, z=0.166550),
    carla.Location(x=7.139555, y=40.387207, z=0.166550),
    carla.Location(x=280.205536, y=7.162271, z=0.166550),
    carla.Location(x=323.233582, y=209.185165, z=0.166550),
    carla.Location(x=180.171509, y=186.201935, z=0.166550),
    carla.Location(x=8.659877, y=300.703247, z=0.166550),
    carla.Location(x=163.308945, y=40.138428, z=0.166550),
    carla.Location(x=343.787231, y=120.349503, z=0.166550),
    carla.Location(x=321.573578, y=270.781342, z=0.166550),
    carla.Location(x=140.799713, y=335.054321, z=0.166550),
    carla.Location(x=84.749725, y=170.120880, z=0.166550),
    carla.Location(x=110.700394, y=-7.368215, z=0.166550),
    carla.Location(x=85.143143, y=120.135941, z=0.166550),
    carla.Location(x=270.058868, y=138.544214, z=0.166550),
    carla.Location(x=6.927190, y=220.525223, z=0.166550),
    carla.Location(x=-6.763899, y=110.043114, z=0.166550),
    carla.Location(x=105.992996, y=322.601440, z=0.166550),
    carla.Location(x=305.507690, y=335.373169, z=0.166550),
    carla.Location(x=207.796509, y=-7.309579, z=0.166550),
]

town02_spawn_transforms = [
    # 上下走
    carla.Transform(location=carla.Location(x=20.993864, y=310.529602, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-11.176726, y=227.555618, z=0.410079),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=54.680199, y=244.863953, z=0.486904),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=177.763611, y=298.696228, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=42.700855, y=182.552460, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=38.424465, y=288.054626, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-10.504429, y=257.655090, z=0.415847),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=119.966827, y=113.677628, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-11.771463, y=171.168427, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=31.394985, y=298.766235, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=49.322750, y=295.020172, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=104.657654, y=101.458557, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=198.968323, y=107.205170, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=57.746449, y=298.669464, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=82.205696, y=112.153366, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-0.291531, y=176.276031, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=95.700775, y=245.570236, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=50.035435, y=226.584503, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=50.177864, y=184.323325, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=106.470215, y=232.380463, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=200.990158, y=119.653053, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=5.131906, y=182.154266, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=169.478210, y=101.706940, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=50.446317, y=257.713196, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=184.779968, y=227.627258, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=142.771042, y=244.317493, z=0.505665),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=180.398346, y=113.134811, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=140.882614, y=310.099243, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=181.030411, y=184.310806, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=-10.747641, y=133.683426, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=182.493454, y=196.190948, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=197.335953, y=282.702042, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=140.826645, y=225.307068, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=0.652097, y=205.923676, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=1.054810, y=291.065918, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=57.875511, y=298.072205, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 上下走
    carla.Transform(location=carla.Location(x=135.823181, y=310.389130, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=-10.699781, y=230.587555, z=0.442042),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=37.331375, y=266.194016, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    # 左右走
    carla.Transform(location=carla.Location(x=196.759384, y=285.257294, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=11.030119, y=113.980629, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=171.798492, y=233.133911, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=93.795898, y=183.596631, z=0.428393),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=55.074425, y=194.724243, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=50.268974, y=102.292050, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=186.515610, y=200.817520, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=-12.118681, y=180.095764, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=180.278931, y=183.058167, z=0.410129),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=3.946357, y=176.823486, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=196.678711, y=191.129639, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),

    carla.Transform(location=carla.Location(x=139.425827, y=204.026138, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=151.439835, y=231.618134, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=-12.816198, y=154.069565, z=0.409521),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=152.695404, y=245.765808, z=0.440685),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=89.540260, y=311.361420, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=151.590439, y=196.585922, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=185.679657, y=255.410278, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=60.835724, y=183.665771, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=71.433311, y=184.651428, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
    carla.Transform(location=carla.Location(x=190.221405, y=100.106232, z=0.405664),
                    rotation=carla.Rotation(pitch=0.000000, yaw=0.000000, roll=0.000000)),
]


town02_des_points = [
    carla.Location(x=100.993864, y=310.529602, z=0.405664),
    carla.Location(x=-11.176726, y=270.555618, z=0.410079),
    carla.Location(x=104.680199, y=244.863953, z=0.486904),
    carla.Location(x=127.763611, y=298.696228, z=0.405664),
    carla.Location(x=100.700855, y=182.552460, z=0.405664),
    carla.Location(x=38.424465, y=238.054626, z=0.405664),
    carla.Location(x=-10.504429, y=300.655090, z=0.415847),
    carla.Location(x=169.966827, y=113.677628, z=0.405664),
    carla.Location(x=-11.771463, y=121.168427, z=0.405664),
    carla.Location(x=5.394985, y=298.766235, z=0.405664),
    carla.Location(x=49.322750, y=255.020172, z=0.405664),
    carla.Location(x=54.657654, y=101.458557, z=0.405664),
    carla.Location(x=198.968323, y=157.205170, z=0.405664),
    carla.Location(x=105.746449, y=298.669464, z=0.405664),
    carla.Location(x=32.205696, y=112.153366, z=0.405664),
    carla.Location(x=-0.291531, y=130.276031, z=0.405664),
    carla.Location(x=145.700775, y=245.570236, z=0.405664),
    carla.Location(x=50.035435, y=201.584503, z=0.405664),
    carla.Location(x=8.177864, y=184.323325, z=0.405664),
    carla.Location(x=56.470215, y=232.380463, z=0.405664),
    carla.Location(x=200.990158, y=159.653053, z=0.405664),
    carla.Location(x=55.131906, y=182.154266, z=0.405664),
    carla.Location(x=119.478210, y=101.706940, z=0.405664),
    carla.Location(x=50.446317, y=287.713196, z=0.405664),
    carla.Location(x=184.779968, y=202.627258, z=0.405664),
    carla.Location(x=102.771042, y=244.317493, z=0.505665),
    carla.Location(x=130.398346, y=113.134811, z=0.405664),
    carla.Location(x=90.882614, y=310.099243, z=0.405664),
    carla.Location(x=150.030411, y=184.310806, z=0.405664),
    carla.Location(x=-10.747641, y=173.683426, z=0.405664),
    carla.Location(x=152.493454, y=196.190948, z=0.405664),
    carla.Location(x=197.335953, y=232.702042, z=0.405664),
    carla.Location(x=140.826645, y=202.307068, z=0.405664),
    carla.Location(x=0.652097, y=255.923676, z=0.405664),
    carla.Location(x=1.054810, y=251.065918, z=0.405664),
    carla.Location(x=97.875511, y=298.072205, z=0.405664),
    carla.Location(x=181.823181, y=310.389130, z=0.405664),
    carla.Location(x=-10.699781, y=190.587555, z=0.442042),
    carla.Location(x=37.331375, y=226.194016, z=0.405664),
    carla.Location(x=196.759384, y=245.257294, z=0.405664),
    carla.Location(x=41.030119, y=113.980629, z=0.405664),
    carla.Location(x=145.798492, y=233.133911, z=0.405664),
    carla.Location(x=133.795898, y=183.596631, z=0.428393),
    carla.Location(x=95.074425, y=194.724243, z=0.405664),
    carla.Location(x=15.268974, y=102.292050, z=0.405664),
    carla.Location(x=186.515610, y=225.817520, z=0.405664),
    carla.Location(x=-12.118681, y=217.095764, z=0.405664),
    carla.Location(x=140.278931, y=183.058167, z=0.410129),
    carla.Location(x=3.946357, y=136.823486, z=0.405664),
    carla.Location(x=196.678711, y=225.129639, z=0.405664),
    carla.Location(x=139.425827, y=226.026138, z=0.405664),
    carla.Location(x=180.439835, y=231.618134, z=0.405664),
    carla.Location(x=-12.816198, y=124.069565, z=0.409521),
    carla.Location(x=178.695404, y=245.765808, z=0.440685),
    carla.Location(x=130.540260, y=311.361420, z=0.405664),
    carla.Location(x=175.590439, y=196.585922, z=0.405664),
    carla.Location(x=185.679657, y=290.410278, z=0.405664),
    carla.Location(x=100.835724, y=183.665771, z=0.405664),
    carla.Location(x=31.433311, y=184.651428, z=0.405664),
    carla.Location(x=150.221405, y=100.106232, z=0.405664),
]



