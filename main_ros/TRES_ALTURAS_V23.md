# Prueba de tres alturas (v23d)

Esta versión reúne el arreglo de cero de v22 y la selección de tres alturas de
apoyo de v23. Según el reporte del operador, v23a se copió y compiló en la
Jetson. v23d es una corrección local pendiente de instalar y probar en la
Jetson; no se ha ensayado una toma física con esta versión.

| Escenario | Altura medida aceptada | Señal visual requerida | Apoyo enviado | Horquillas |
| --- | ---: | --- | ---: | ---: |
| Piso | 0 ± 5 mm | Base azul visible en tres zonas; sin marca de rack o base | 0 mm | 0 mm |
| Rack | 20 ± 5 mm | Línea roja inferior y patas azules; QR si tapa las franjas de la caja | 20 mm | 23,6 mm |
| Base negra | 50 ± 5 mm | Plataforma oscura visible, o altura estable si se ven las tres patas azules | 50 mm | 53,6 mm |

Una altura intermedia o una marca contradictoria deja la prueba en espera.
El rack requiere línea roja y 20 ± 5 mm. Se requieren cinco lecturas válidas
concordantes por clase. READY dura 15 segundos; al pulsar R se requiere otra
imagen, y la maniobra vuelve a confirmar la misma clase antes de mover.
`--auto-face` conserva la opción explícita de asumir sólo el piso si la base
azul no se ve en las tres zonas y la cara está a altura de piso; para comprobar
la regla 0 ± 5 mm, inicia la prueba sin esa opción.

## Comprobación con imágenes reales

Con la base negra, las patas azules pueden ocultarse o aparentar alturas
distintas por la plataforma. v23d mide además la altura del borde superior de
la caja en la misma profundidad de su cara frontal y la compara con los 120 mm
físicos de caja. Si las patas no dan una medida consistente, se acepta esa
segunda medida **sólo** cuando cae en 50 ± 5 mm, se ve una franja oscura ancha
con transición al piso debajo y no aparece una línea roja. La medición habitual
de tres patas se conserva para piso y rack.

En el rack, el QR del frente puede tapar las franjas y romper la detección
habitual de la caja. Si eso ocurre, el QR ubica la cara frontal. La altura
calculada debe ser 20 ± 5 mm y debe verse tanto el pallet azul como la barra
roja inferior justo en la fila proyectada para ese apoyo. Un QR o una barra
roja por sí solos no habilitan la toma.

| Fotograma real | Altura de apoyo local | Clase |
| --- | ---: | --- |
| Piso blanco, sin plataforma | −0,5 mm | Piso |
| Base negra, piso blanco | 52,5 mm | Base negra |
| Base negra, piso gris, lejos | 48,1 mm | Base negra |
| Base negra, piso gris, cerca | 53,6 mm | Base negra |
| Rack rojo, toma cercana | 21,4 mm | Rack |
| Rack rojo, toma descentrada | 22,3 mm | Rack, pero desalineado |
| Rack rojo, toma lejana | Sin medición válida | Espera |

Falta un fotograma real del pallet directamente sobre el **piso gris** para
verificar ese fondo con la iluminación definitiva. Tampoco se ha comprobado
físicamente si la compensación de 3,6 mm
deja la horquilla donde se necesita. En el fotograma de base negra sobre blanco
la cara quedó a +22 mm lateral, fuera del límite de alineación de 18 mm; las
dos tomas del piso gris sí quedaron dentro de ese límite. La segunda toma del
rack quedó a −29 mm lateral y requiere alinear el robot o la caja.

## Instalación posterior por SSH

El paquete contiene rutas relativas a la raíz `autonomous-warehouse-robot`,
incluido el arreglo v22 y la corrección v23a. Con el stack detenido, ejecuta
**desde EnerLap**, en una terminal cuyo prompt sea `ener@EnerLap`:

```bash
scp "/home/ener/Documents/Codex/2026-12-04/puedes-leer-y-revisar-el-chat/outputs/puzzlebot_tres_alturas_v23d.tar.gz" puzzlebot@10.160.123.129:/tmp/
ssh puzzlebot@10.160.123.129
```

Ya dentro de la Jetson, con prompt `puzzlebot@jetson`:

```bash
cd /home/puzzlebot/te3003b_ws/src/autonomous-warehouse-robot
tar -tzf /tmp/puzzlebot_tres_alturas_v23d.tar.gz
tar -xzf /tmp/puzzlebot_tres_alturas_v23d.tar.gz
cd /home/puzzlebot/te3003b_ws
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH COLCON_CURRENT_PREFIX
source /opt/ros/humble/setup.bash
source /home/puzzlebot/ros2_packages_ws/install/local_setup.bash
colcon build --packages-select main_ros
source install/local_setup.bash
```

Arranca los servicios de la terminal 1 y **después** el panel de la terminal 8.
En la terminal 1 usa `ros2 launch main_ros forklift_real_trial.launch.py`. En
la terminal 8 usa:

```bash
CFG="$(ros2 pkg prefix main_ros)/share/main_ros/config/forklift/pick_real_10cm_classical_trial.json"
ros2 run main_ros forklift_trial_dashboard --config "$CFG"
```

Antes de pulsar R, comprueba `Altura 0.0 mm` y `Operar READY_STOPPED`. Primero
ejecuta el panel sin `--execute`, colocando por separado la caja en las tres
superficies, para observar la clase, altura medida y objetivo. Conserva imagen
rectificada y `CameraInfo` del piso gris. Sólo habilita `--execute`
después de revisar las lecturas y verificar físicamente las posiciones del
elevador.
