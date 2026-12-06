# Prueba de toma en el PuzzleBot real (flujo anterior)

> Para la integración actual de tres casos por visión y subida según el caso,
> usa [TRES_CASOS_V27.md](TRES_CASOS_V27.md). Los pasos siguientes describen
> una prueba anterior con IR y LiDAR.

Esta prueba usa sólo la máquina de estados de toma: mide la caja con cámara e IR1,
elige piso o primer nivel, la toma mediante `forklift_bridge` y
`forklift_pick_back`, y comprueba con odometría que el robot regresa al lugar
donde empezó. No necesita mapa ni misión de almacén.

## Actualizar código y modelo en la Jetson

La rama `main` nueva trae cámara C++ a 640x480/15 fps, `near_box.yaml` para
640x480, ONNX nuevos y detector TensorRT sin PyTorch. El `.engine` se construye
en la propia Jetson desde `boxes_seg_v2.onnx`: un motor de otra máquina o
versión de TensorRT no es intercambiable. Revisa primero los cambios locales:

```bash
cd ~/te3003b_ws/src/autonomous-warehouse-robot
git status --short
git fetch origin main
git log -1 --oneline origin/main
```

Con el árbol limpio y sobre `main`, actualiza con `git merge --ff-only origin/main`.
Si aparecen cambios locales o la rama no avanza en línea recta, revisa el diff
antes de mezclar. Desde la carpeta raíz de esta copia local del repositorio,
en la laptop, copia la prueba adaptada:

```bash
scp real_pick_trial_bundle.tar.gz jetson:/home/puzzlebot/
```

Si `jetson` no es un alias SSH disponible, usa `puzzlebot@IP_ACTUAL` en su
lugar. En la Jetson:

```bash
cd ~/te3003b_ws/src/autonomous-warehouse-robot
tar -xzf ~/real_pick_trial_bundle.tar.gz
cd ~/te3003b_ws
source /opt/ros/humble/setup.bash
source ~/forklift_ws/install/setup.bash
colcon build --packages-select main_ros_cpp main_ros
source install/setup.bash
ros2 run main_ros real_pick_trial --help
```

Con el stack apagado, identifica los archivos y comprueba el tamaño real de
entrada. El YAML nuevo dice 640x480; confirma el modelo cargándolo. Una cámara
640x480 pasada por un modelo 640x640 produce relleno gris en la entrada.

```bash
cd ~/te3003b_ws/src/autonomous-warehouse-robot
ls -lh main_ros/main_ros/vision/models/boxes_seg_v2.*
python3 -c 'import tensorrt as trt; print(trt.__version__)'
python3 main_ros/scripts/jetson/inspect_models.py main_ros/main_ros/vision/models/boxes_seg_v2.onnx --runs 3
```

Si falta `tensorrt` para Python 3.8, `main_ros/scripts/jetson/install_tensorrt_python.sh`
construye los enlaces para el TensorRT instalado. Requiere red y tiempo; ejecútalo
con cámara, detectores y demás nodos apagados. Luego genera y mide el motor:

```bash
cd ~/te3003b_ws/src/autonomous-warehouse-robot
FORCE=1 bash main_ros/scripts/jetson/build_engines.sh boxes_seg_v2.onnx
python3 main_ros/scripts/jetson/inspect_models.py main_ros/main_ros/vision/models/boxes_seg_v2.engine --runs 5
```

El resultado debe indicar entrada 640x480 y backend TensorRT. Si alguna orden
falla, guarda su salida y no pases aún a la toma física.

## Preparación

El robot debe estar detenido, de frente a **una sola caja**; deja espacio libre
detrás para que pueda retroceder. Deben estar funcionando cámara, LiDAR,
`/wheel/odom`, la base que recibe `/cmd_vel_in`, `control_forklift controlador`
y `control_forklift operar`. Espera a que este último anuncie `READY_STOPPED`
tras tocar D3 o D5. El puerto serie lo abre únicamente `controlador`.

En cada terminal nueva de la Jetson:

```bash
source /opt/ros/humble/setup.bash
source ~/forklift_ws/install/setup.bash
source ~/te3003b_ws/install/setup.bash
```

Inicia la cámara C++ (si ya estaba corriendo, no abras una segunda cámara):

```bash
ros2 launch main_ros vision.launch.py
```

Inicia sólo el detector cercano. Arranca dormido; `real_pick_trial` lo despierta
al buscar la caja y lo apaga después de medir. `box_target` usa la imagen
rectificada; `forklift_pick_back` usa `/camera/image_raw` según `pick_real.json`
y la comprueba por separado cuando se ordena la toma.

```bash
REPO=~/te3003b_ws/src/autonomous-warehouse-robot
MODEL="$REPO/main_ros/main_ros/vision/models/boxes_seg_v2.engine"
SETTINGS="$REPO/main_ros/config/near_box.yaml"
ros2 run main_ros box_target --ros-args -p model:="$MODEL" \
  -p settings:="$SETTINGS" -p image_topic:=/camera/image_rect \
  -p enabled:=false -p max_rate_hz:=2.0 \
  -p min_conf:=0.45 -p min_color_fraction:=0.15
```

Para un diagnóstico temporal con ONNX en CPU, cambia sólo la extensión de
`MODEL` a `.onnx`; puede tardar más de un segundo por cuadro. Comprueba
`/box_target/status` para ver `backend`, `enabled` y `ms`.

En otra terminal inicia el bridge físico:

```bash
ros2 run main_ros forklift_bridge --ros-args \
  -p pick_config:=pick_real.json -p base_cmd_topic:=/cmd_vel_in
```

## Referencia del piso, sin mover el robot

Pon una caja completa en el piso y colócala a la distancia de toma ya ensayada.
En otra terminal:

```bash
PICK_CONFIG=$(ros2 pkg prefix main_ros)/share/main_ros/config/forklift/pick_real.json
ros2 run main_ros real_pick_trial --config "$PICK_CONFIG" \
  --detector-image-topic /camera/image_rect
```

Espera `MEASURED`. La salida muestra `caja=... mm`, `base Z=... mm`,
`distancia=... cm` y `lateral=... mm`. Anota el número de `base Z`: será
`--floor-z-mm`. Esta referencia compensa la diferencia entre el montaje real
de la cámara y su transformación del JSON. El modo sin `--execute` no envía
órdenes de movimiento. Si queda en `WAIT_SENSORS`, el detalle indica qué
sensor o borde de caja falta. El detector debe ver **todo el contorno**; una
caja cortada por la imagen no sirve para calcular la altura.

## Toma y regreso

Con la misma referencia del piso, ejecuta el nodo en otra ocasión:

```bash
ros2 run main_ros real_pick_trial --config "$PICK_CONFIG" \
  --floor-z-mm VALOR_ANOTADO --execute \
  --detector-image-topic /camera/image_rect
```

Espera `READY` y comprueba que el nivel anunciado sea el físico. El nodo sólo
elige `floor` (0 mm) o `first` (20 mm) si el fondo medido queda a no más de
7 mm de ese nivel. Requiere una imagen nueva con caja completa, altura
razonable, IR1 `OK`, elevador detenido, base detenida, distancia y alineación
dentro de la ventana configurada. Al medir, apaga el detector. La medida se
invalida si cambian base/IR/elevador o pasan 15 segundos; entonces busca otra.

Para iniciar **una** toma:

```bash
ros2 topic pub --once /forklift/trial/command std_msgs/msg/String "{data: 'Ready Pick Up'}"
```

Verás `PICKING` y luego `RETURNED` con el error de regreso, o `ERROR` con la
causa. `forklift_pick_back` verifica por sí mismo que la caja siga en las
horquillas y que vuelva cerca del punto de partida; esta prueba añade una
segunda comparación de odometría (máximo 3 cm y 5 grados).

Para cancelar una toma en curso:

```bash
ros2 topic pub --once /forklift/trial/command std_msgs/msg/String "{data: 'STOP'}"
```

También se puede usar Ctrl+C en el nodo de prueba: solicita cancelar la
acción y espera su resultado. Si necesitas repetir la toma, reinicia el nodo
después de retirar la caja. El estado JSON está en `/forklift/trial/status`.
