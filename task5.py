import numpy as np
import random
from PIL import Image, ImageTk
from math import floor, ceil
import tkinter as tk
from numba import njit

# Функция для вычисления барицентрических координат
@njit(cache=True)
def barycentric_coordinates(x, y, x0, y0, x1, y1, x2, y2):
    denumerator = (x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2) # Удвоенная площадь треугольника (полигона целиком)
    lambda0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / denumerator # Удвоенная плозадь треугольника, образованного данной точкой и вершинами 1 и 2
    lambda1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / denumerator # Удвоенная площадь треугольника, образованного данной точкой и вершинами 0 и 2
    lambda2 = 1.0 - lambda0 - lambda1 # Так как барицентрические координаты в сумме дают 1, вычисляем лямбда 2
    return lambda0, lambda1, lambda2

# Функция отрисовки треугольника
@njit(cache=True)
def triangle(x0, y0, x1, y1, x2, y2, z0, z1, z2, I0, I1, I2, u0, u1, u2, v0, v1, v2, img_mat, z_buffer, brightness_koef, texture, texture_h, texture_w): # x0, y0, x1, y1, x2, y2 - экранные коорлинаты, z0, z1, z2 - глубина вершины

    H, W = img_mat.shape[0], img_mat.shape[1] # Определяем ширину и высоту по матрице

    # Ограничивающий прямоугольник (описан вокруг треугольника, чтобы не перебирать все пиксели), определяем границы с округлением, чтобы захватить все пиксели с учетом дробных частей
    xmin = floor(min(min(x0, x1), x2))
    xmax = ceil(max(max(x0, x1), x2))
    ymin = floor(min(min(y0, y1), y2))
    ymax = ceil(max(max(y0, y1), y2))

    # Не рисуем треугольник, если он целиком вне экрана
    if xmax < 0 or xmin >= W or ymax < 0 or ymin >= H:
        return

    # Частичное отсечение, если только часть ограничивающего прямоугольника вне экрана
    if xmin < 0: xmin = 0
    if ymin < 0: ymin = 0
    if xmax >= W: xmax = W - 1
    if ymax >= H: ymax = H - 1

    # Построчно проходим по ограничивающему прямоугольнику включая ymax и xmax
    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):
            l0, l1, l2 = barycentric_coordinates(x + 0.5, y + 0.5, x0, y0, x1, y1, x2, y2) # Cчитаем барицентрические координаты для центра текущего пикселя
            if l0 >= 0 and l1 >= 0 and l2 >= 0: # Если точка внутри треугольника

                z = l0 * z0 + l1 * z1 + l2 * z2 # Линейная интерполяция z по треугольнику (считаем z текущей точки по z вершин треугольника)

                # Отрисовываем то, что ближе к нам по z и обновляем z-буфер
                if z < z_buffer[y, x]: # Определение глубины для текущего пикселя и сравнение с z-буфером

                    # Вычисляем линейную интерполяцию u и v по треугольнику (координаты текстуры для точки по вершинам полигона)
                    u = l0 * u0 + l1 * u1+ l2 * u2
                    v = l0 * v0 + l1 * v1 + l2 * v2

                    # Находим координаты точки на изображении текстуры, цвет которой будем использовать
                    tx = int(u * (texture_w - 1) + 0.5) # -1 для высоты и ширины, чтобы не выйти за пределы массивы, +0.5 для округления к ближайшему числу
                    ty = int((1.0 - v) * (texture_h - 1) + 0.5) # 1.0 - v, чтобы правильно инвертировать ось

                    # Ограничиваем, чтобы не выйти за края изображения
                    if tx < 0: tx = 0
                    if ty < 0: ty = 0
                    if tx >= texture_w: tx = texture_w - 1
                    if ty >= texture_h: ty = texture_h - 1

                    # Берём цвета из текстуры по расчитанным координатам
                    texture_r = texture[ty, tx, 0]
                    texture_g = texture[ty, tx, 1]
                    texture_b = texture[ty, tx, 2]

                    # Считаем освещение по Гуро
                    I = l0 * I0 + l1 * I1 + l2 * I2
                    brightness = -255.0 * I

                    # Ограничиваем яркость крайними значениями каналов
                    if brightness < 0: brightness = 0
                    if brightness > 255: brightness = 255

                    # Итоговыя яркость (нормируем, чтобы получить коэффициент)
                    color_koef = (brightness / 255) * brightness_koef 

                    # Считаем цветовые каналы
                    r = int(texture_r * color_koef)
                    g = int(texture_g * color_koef)
                    b = int(texture_b * color_koef)

                    # Проверяем ограничения
                    if r > 255: r = 255
                    if g > 255: g = 255
                    if b > 255: b = 255
                    if r < 0: r = 0
                    if g < 0: g = 0
                    if b < 0: b = 0

                    # Заполняем цветовые каналы на итоговой картинке
                    img_mat[y, x, 0] = r
                    img_mat[y, x, 1] = g
                    img_mat[y, x, 2] = b     
                    z_buffer[y, x] = z # Обновляем z-буфер ближайшей глубиной         

@njit(cache=True)
def calculate_vertices_normals(vertices, faces):
    face_normals = np.zeros((len(faces), 3)) # Создаём массив нормалей к граням

    for i in range(len(faces)): # Проходимся по всем полигонам
        # Находим индексы вершин в списке полигонов
        i0 = faces[i, 0]
        i1 = faces[i, 1]
        i2 = faces[i, 2]
        # Находим вершины полигона по найденным индексам вершин
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        # Считаем нормали по трём координатам, используя векторное произведение вектора из v0 в v1 и вектора из v0 в v2
        face_normals[i, 0] = (v1[1] - v0[1]) * (v2[2] - v0[2]) - (v1[2] - v0[2]) * (v2[1] - v0[1])
        face_normals[i, 1] = (v1[2] - v0[2]) * (v2[0] - v0[0]) - (v1[0] - v0[0]) * (v2[2] - v0[2])
        face_normals[i, 2] = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])

    # Копим нормали для каждой вершины (складываем нормали граней, смежных вершине)
    vertices_normals = np.zeros_like(vertices)
    for i in range(len(faces)): # Проходим по всем граням
        for k in range(3): # Берём каждую вершину
            vertices_normals[faces[i, k]] += face_normals[i] # Прибавляем нормаль смежной грани к нормали вершины

    # Нормировка номрали
    for i in range(len(vertices_normals)):
        # Вычисляем длину для каждой номрали
        lenght = np.sqrt(vertices_normals[i, 0] * vertices_normals[i, 0] + 
                         vertices_normals[i, 1] * vertices_normals[i, 1] +
                         vertices_normals[i, 2] * vertices_normals[i, 2])
        if lenght > 0: # Если длина положительная, нормируем нормаль
            vertices_normals[i] /= lenght

    return vertices_normals # Возвращаем массив нормалей вершин

# Функция рендера модели (основной цикл отрисовки)
@njit(cache=True)
def render_model(vertices, vertices_normals, faces, uv, face_uv, img_mat, z_buffer, cx, cy, scale, center_x, center_y, center_z, brightness_koef, perspective, depth_offset, texture, texture_h, texture_w):
    # Сбрасываем изображение(заполняем матрицу чёрным, заполняем z-buffer бесконечностями)
    img_mat[...] = 0
    z_buffer[...] = np.inf

    # Вектор направление света
    lx = 0.0
    ly = 1.0
    lz = 0.0

    # Цикл отрисовки модели
    for i in range(len(faces)): # Проходимся по всем полигонам
        # Находим индексы вершин в списке полигонов
        i0 = faces[i, 0]
        i1 = faces[i, 1]
        i2 = faces[i, 2]
        # Находим вершины полигона по найденным индексам вершин
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]

        # Находим нормали вершин полигона по индексам
        n0 = vertices_normals[i0]
        n1 = vertices_normals[i1]
        n2 = vertices_normals[i2]

        # Вычисляем интенсивность в каждой вершине
        I0 = n0[0] * lx + n0[1] * ly + n0[2] * lz
        I1 = n1[0] * lx + n1[1] * ly + n1[2] * lz
        I2 = n2[0] * lx + n2[1] * ly + n2[2] * lz

        # Перевод трехмерных координат в двумерные (мировые в экранные)
        if perspective: # Если флаг true, отрисовываем перспективу (деление на глубину)
            # Сдвигаем камеру для на расстояние depth_offset от центра модели корректной проекции
            d0 = v0[1] + depth_offset
            d1 = v1[1] + depth_offset
            d2 = v2[1] + depth_offset

            if(d0 < 0.01 or d1 < 0.01 or d2 < 0.01): # Проверка деления на отрицательные и малые числа
                continue
            else:
                # Делим на глубину и умножаем на расстояние от камеры до модели (нормируем, так как иначе делим экранные координаты на мировые координаты)
                px0 = (-v0[0] * scale * depth_offset) / d0 + cx
                py0 = (-v0[2] * scale * depth_offset) / d0 + cy
                
                px1 = (-v1[0] * scale * depth_offset) / d1 + cx
                py1 = (-v1[2] * scale * depth_offset) / d1 + cy
                
                px2 = (-v2[0] * scale * depth_offset) / d2 + cx
                py2 = (-v2[2] * scale * depth_offset) / d2 + cy
        else:
            # Если false, отрисовываем параллельную проекцию
            px0 = -v0[0] * scale + cx
            py0 = -v0[2] * scale + cy
                        
            px1 = -v1[0] * scale + cx
            py1 = -v1[2] * scale + cy
                        
            px2 = -v2[0] * scale + cx
            py2 = -v2[2] * scale + cy

        # Находим индексы текстурных координат для текущего полигона
        t0 = face_uv[i, 0]
        t1 = face_uv[i, 1]
        t2 = face_uv[i, 2]

        # Определеяем координаты u по индексу
        tu0 = uv[t0, 0]
        tu1 = uv[t1, 0]
        tu2 = uv[t2, 0]

        # Определяем координаты v по индексу
        tv0 = uv[t0, 1]
        tv1 = uv[t1, 1]
        tv2 = uv[t2, 1]

        # Отрисовка полигона
        triangle(px0, py0, px1, py1, px2, py2, v0[1], v1[1], v2[1], I0, I1, I2, tu0, tu1, tu2, tv0, tv1, tv2, img_mat, z_buffer, brightness_koef, texture, texture_h, texture_w)

# Собираем сцену (класс для входных данных из файла)
class Scene:
    # Инициализация сцены (собираем вершины и полигоны, считаем габариты модели)
    def __init__(self, obj_path):
        self.vertices = [] # Список вершин, каждый элемент - координаты вершины x,y,z
        self.faces = [] # Список полигонов, каждый эелмент хранит индексы вершит (какая с какой соединяется, для образования полигона)
        self.uv = [] # Список координат текстур
        self.face_uv = [] # Индексы текстурных координат для каждой грани
        self.load_obj(obj_path)

        # Превращаем списки в numpy массивы
        self.vertices = np.array(self.vertices, dtype=np.float64)
        self.faces = np.array(self.faces, dtype=np.int32)
        self.uv = np.array(self.uv, dtype=np.float64)
        self.face_uv = np.array(self.face_uv, dtype=np.int32)

        # Создаём копию исходных вершин
        self.original_vertices = np.copy(self.vertices)

        # Вычисление габаритов модели (ограничивающий параллелепипед, в который вписана модель)
        min_vals = self.vertices.min(axis=0) # Минимальные значение по осям
        max_vals = self.vertices.max(axis=0) # Максимальные значения по осям

        # Находим центры по осям
        self.center_x = (min_vals[0] + max_vals[0]) / 2.0
        self.center_y = (min_vals[1] + max_vals[1]) / 2.0
        self.center_z = (min_vals[2] + max_vals[2]) / 2.0

        # Масштаб берем по максимальной стороне x, y или z (считаем размеры сторон и определяем самую большую)
        self.size_x = max_vals[0] - min_vals[0]
        self.size_y = max_vals[1] - min_vals[1]
        self.size_z = max_vals[2] - min_vals[2]
        self.max_size = max(self.size_x, self.size_y, self.size_z)

        if self.max_size == 0: self.max_size = 1 
        self.scale = 900.0 / self.max_size # Вычисляем масштабный коэффициент, (для перевода из мировых в экранные) максимальная сторона будет ровно 900 пикселей

        self.model_scale = 1.0 # Масштаб самой модели в мировых координатах

        # Коэфициенты для яркости
        self.brightness_koef = 1.0

        # Углы поворота
        self.angle_x = 0.0
        self.angle_y = 0.0
        self.angle_z = 0.0

        # Сдвиги самой модели в мировых координатах
        self.translation_x = 0.0
        self.translation_y = 0.0
        self.translation_z = 0.0

        # Создаём массив нормалей к каждой вершине, повторяя форму массива вершин
        self.vertices_normals = np.zeros_like(self.vertices)

        self.apply_changes() # Расчитываем первоначальные параметры модели

    # Метод для парсинга файла
    def load_obj(self, filename):
        with open(filename) as file: # Открытие файла модели
            for s in file: # Парсим файл
                s1 = s.split() # Разбиваем строку по пробельным символам и записываем куски как элементы списка строк
                if not s1:  # если список пустой (строка была пустой), пропускаем её
                    continue
                if(s1[0] == 'v'): # Если первый элемент списка "v", значит в строке координаты вершины
                    self.vertices.append([float(s1[1]), float(s1[2]), float(s1[3])]) # Добавляем вершину в конец списка (элемент списка вершина в виде её координат)
                elif(s1[0] == 'vt'):
                    self.uv.append([float(s1[1]), float(s1[2])])
                elif(s1[0] == 'f'): # Если первый элемент списка "f", значит в строке полигон (записан в виде a/b/c d/e/f g/h/i где первые числа - индексы вершин, начиная с 1)
                    v0_parts = s1[1].split('/') # Разбиваем первую тройку по /
                    v1_parts = s1[2].split('/') # Также разбиваем вторую тройку по /
                    v2_parts = s1[3].split('/') # Также разюиваем третью тройку по /

                    i0 = int(v0_parts[0]) - 1 # Берём первые числа из каждой тройки (индексы вершин) и вычитаем 1 для правильной индексации
                    i1 = int(v1_parts[0]) - 1 
                    i2 = int(v2_parts[0]) - 1 
                    self.faces.append([i0, i1, i2]) # Добавляем в список полигона

                    # Проверяем наличие индексов текстур (вторые числа троек)
                    if len(v0_parts) > 1 and v0_parts[1] != '':
                        t0 = int(v0_parts[1]) - 1 # Берём вторые числа из каждой тройки и вычитаем 1
                        t1 = int(v1_parts[1]) - 1
                        t2 = int(v2_parts[1]) - 1
                        self.face_uv.append([t0, t1, t2]) # Добавляем в список индексы текстурных координат в список
                    else:
                        self.face_uv.append([0, 0, 0]) # Если текстурных координат нету, добавляем нулевые индексы

    # Функция для определения матрицы поворота
    def rotation_matrix(self, angle, axis):
        theta = np.radians(angle)
        c, s = np.cos(theta), np.sin(theta)

        # Возвращаем матрицу в соответствии с выбранной осью
        if(axis == 0):
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
        if(axis == 1):
            return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float64)
        if(axis == 2):
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    # Собираем произведение матриц поворота в одну матрицу
    def combined_matrix(self):
        Rx = self.rotation_matrix(self.angle_x, 0)
        Ry = self.rotation_matrix(self.angle_y, 1)
        Rz = self.rotation_matrix(self.angle_z, 2)
        return Rx @ Ry @ Rz

    # Функиця трансформации вершин
    def apply_changes(self):
        R = self.combined_matrix() # Собираем матрицу поворота

        # Сдвиг начала координат в трёхмерных координатах (до перевода в экранные)
        x = self.original_vertices[:, 0] - self.center_x
        y = self.original_vertices[:, 1] - self.center_y
        z = self.original_vertices[:, 2] - self.center_z

        # Масштабирование самой модели в мировых координатах
        x *= self.model_scale
        y *= self.model_scale
        z *= self.model_scale

        # Применяем поворот, получаем новый вектор, умножая строку на столбец
        new_x = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
        new_y = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
        new_z = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z

        # Обновляем координаты вершин, также, учитываем сдвиг самой модели
        self.vertices[:, 0] = new_x + self.translation_x
        self.vertices[:, 1] = new_y + self.translation_y
        self.vertices[:, 2] = new_z + self.translation_z

        # Вычисляем нормали к вершинам
        self.vertices_normals = calculate_vertices_normals(self.vertices, self.faces)

# Класс для отрисовки
class Renderer:
    # Метод инициализации рендера (принимаем данные по размеру изображения и находим центр переданного холста)
    def __init__(self, H, W, texture_path):
        # Присваиваем длину и ширину в объект рендера
        self.W = W 
        self.H = H

        self.perspective = False # Флаг перспективы (рисуем перспективную проекцию или параллельную)

        # Загружаем изображение текстуры
        texture_img = Image.open(texture_path).convert('RGB')
        self.texture = np.array(texture_img, dtype=np.uint8) # Преобразуем в numpy массив
        self.texture_h = self.texture.shape[0] # Определяем высоту изображения текстуры
        self.texture_w = self.texture.shape[1] # Определяем ширину изображения текстуры

        self.img_mat = np.zeros((H, W, 3), dtype=np.uint8) # Трёхмерный массив, матрица чёрных пикселей 1000 на 1000, начальная матрица для отрисовки
        self.z_buffer = np.full((H, W), np.inf) # z-буфер, двумерный массив 1000 на 1000, заполненный бесконечностями

        # Находим центр холста
        self.cx = W / 2
        self.cy = H / 2

    # Метод рендера, вызываем функцию и передаём в нее все переменные для отрисовки, который вне класса для обёртки в njit
    def render(self, scene):
        depth_offset = scene.max_size * 2.0 # Сдвиг камеры, так как изначально находимся внутри модели
        render_model(scene.vertices, scene.vertices_normals, scene.faces, scene.uv, scene.face_uv, self.img_mat, self.z_buffer, self.cx, self.cy, scene.scale, scene.center_x, scene.center_y, scene.center_z, scene.brightness_koef, self.perspective, depth_offset, self.texture, self.texture_h, self.texture_w)

# Класс интерфейса
class App:
    def __init__(self, scene, renderer, win_w = 900, win_h = 900):
        self.scene = scene
        self.renderer = renderer

        # Оставляем как есть
        # Окно верхнего уровня
        self.root = tk.Tk()
        # Размеры окна
        self.root.geometry(f"{win_w}x{win_h}")
        # Область для рисования внутри окна
        self.canvas = tk.Canvas(self.root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.focus_set()
        # Обновление изображения при изменении размеров окна
        self.canvas.bind('<Configure>', lambda e: self._refit())
        # Привязка обработчика клавиш
        self.root.bind('<Key>', self.on_key)

        # Изображение внутри окна
        self.photo = None
        self.full_image = None

        self.render()

    # Бинды для изменения масштаба, яркости, цвета и сохранения
    def on_key(self, event):
        k = event.keysym

        # Изменения масштаба модели
        if k == 't':
            self.scene.model_scale *= 1.1
            self.scene.apply_changes()
        elif k == 'r':
            self.scene.model_scale /= 1.1
            self.scene.apply_changes()

        # Изменения масштаба модели
        elif k == 'g':
            self.scene.scale *= 1.1
        elif k == 'f':
            self.scene.scale /= 1.1

        # Изменение яркости
        elif k == 'x':
            self.scene.brightness_koef *= 1.1
        elif k == 'z':
            self.scene.brightness_koef /= 1.1

        # Изменение поворота
        elif k == 's':
            self.scene.angle_x += 10
            self.scene.apply_changes()
        elif k == 'w':
            self.scene.angle_x -= 10
            self.scene.apply_changes()
        elif k == 'd':
            self.scene.angle_y += 10
            self.scene.apply_changes()
        elif k == 'a':
            self.scene.angle_y -= 10
            self.scene.apply_changes()
        elif k == 'q':
            self.scene.angle_z += 10
            self.scene.apply_changes()
        elif k == 'e':
            self.scene.angle_z -= 10
            self.scene.apply_changes()

        # Изменение сдвигов модели
        elif k == 'Left':
            self.scene.translation_x += 10
            self.scene.apply_changes()
        elif k == 'Right':
            self.scene.translation_x -= 10
            self.scene.apply_changes()
        elif k == 'Up':
            self.scene.translation_z += 10
            self.scene.apply_changes()
        elif k == 'Down':
            self.scene.translation_z -= 10
            self.scene.apply_changes()
        elif k == 'u':
            self.scene.translation_y += 10
            self.scene.apply_changes()
        elif k == 'y':
            self.scene.translation_y -= 10
            self.scene.apply_changes()

        # Изменение проекции
        elif k == 'v':
            if self.renderer.perspective:
                self.renderer.perspective = False
            else:
                self.renderer.perspective = True

        # Сохранение изображения
        elif k == 'space':
            Image.fromarray(self.renderer.img_mat).save('img.png')
            return 'break'
        else: 
            return

        self.render()
        # Не обрабатываем дальше – return 'brake'
        return 'break'

    def render(self):
        self.renderer.render(self.scene)
        self.full_image = Image.fromarray(self.renderer.img_mat)
        self._refit()

    # скопировать как есть
    def _refit(self):
        # Если ещё не отрендерилось, пропускаем
        if self.full_image is None: return
        # Ширина и высота области для рисования
        ww = self.canvas.winfo_width()
        wh = self.canvas.winfo_height()
        # Если вдруг сделали область слишком маленькой
        if ww < 10 or wh < 10: return
        # Вписать с сохранением пропорций
        s = min(ww / self.renderer.W, wh / self.renderer.H)
        dw = max(1, int(self.renderer.W * s))
        dh = max(1, int(self.renderer.H * s))
        disp = self.full_image.resize((dw, dh), Image.BILINEAR)
        # Очень важно сохранить ImageTk.PhotoImage(disp) в поле класса
        # Если оно будет локальным, то удалится после выхода сборщиком мусора
        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete('all')
        self.canvas.create_image(ww // 2, wh // 2, image=self.photo)   

    # скопировать как есть
    def run(self):
        self.root.mainloop()

# Основной блок кода, передаём имя файла размеры изображения, создаём объекты класса
if __name__ == '__main__':
    scene = Scene('Borderlands cosplay-obj.obj')
    renderer = Renderer(1000, 1000, 'Borderlands cosplay-obj_0.jpg')
    renderer.render(scene)
    App(scene, renderer).run()
              

