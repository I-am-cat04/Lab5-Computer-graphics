import numpy as np
from PIL import Image, ImageOps
import math
import random

width = 2000
height = 2000
ax = 10000
ay = 10000
u0 = width / 2
v0 = height / 2
z_shift = 1.0

img_mat = np.zeros((height, width, 3), dtype=np.uint8)
z_buffer = np.full((height, width), 99999999.9)

# Загрузка модели
def load_model(obj_filename):
    v = []
    vt = []
    vn = []
    f = []

    file = open(obj_filename)
    for s in file:
        s = s.strip()
        if not s:
            continue

        sp = s.split()
        if sp[0] == 'v':
            v.append([float(sp[1]), float(sp[2]), float(sp[3])])
        elif sp[0] == 'vt':
            vt.append([float(sp[1]), float(sp[2])])
        elif sp[0] == 'vn':
            vn.append([float(sp[1]), float(sp[2]), float(sp[3])])
        elif sp[0] == 'f':
            face_vertices = []
            face_textures = []
            face_normals = []

            # Сбор всех вершин полигона
            for i in range(1, len(sp)):
                parts = sp[i].split('/')

                v_idx = int(parts[0]) - 1
                face_vertices.append(v_idx)

                vt_idx = -1
                if len(parts) > 1 and parts[1]:
                    vt_idx = int(parts[1]) - 1
                face_textures.append(vt_idx)

                vn_idx = -1
                if len(parts) > 2 and parts[2]:
                    vn_idx = int(parts[2]) - 1
                face_normals.append(vn_idx)

            for i in range(1, len(face_vertices) - 1):
                f.append([
                    face_vertices[0], face_vertices[i], face_vertices[i + 1],
                    face_textures[0], face_textures[i], face_textures[i + 1],
                    face_normals[0], face_normals[i], face_normals[i + 1]
                ])
    file.close()

    if not vn and v:
        vn = [[0.0, 0.0, 0.0] for _ in range(len(v))]
        for face in f:
            x0 = v[face[0]][0]
            y0 = v[face[0]][1]
            z0 = v[face[0]][2]
            x1 = v[face[1]][0]
            y1 = v[face[1]][1]
            z1 = v[face[1]][2]
            x2 = v[face[2]][0]
            y2 = v[face[2]][1]
            z2 = v[face[2]][2]

            n = np.cross([x1 - x2, y1 - y2, z1 - z2], [x1 - x0, y1 - y0, z1 - z0])

            vn[face[0]][0] += n[0]
            vn[face[0]][1] += n[1]
            vn[face[0]][2] += n[2]
            vn[face[1]][0] += n[0]
            vn[face[1]][1] += n[1]
            vn[face[1]][2] += n[2]
            vn[face[2]][0] += n[0]
            vn[face[2]][1] += n[1]
            vn[face[2]][2] += n[2]

        for i in range(len(vn)):
            length = math.sqrt(vn[i][0] * vn[i][0] + vn[i][1] * vn[i][1] + vn[i][2] * vn[i][2])
            if length > 0:
                vn[i][0] /= length
                vn[i][1] /= length
                vn[i][2] /= length

    return v, vt, vn, f

# Функция для поворота матрицы
def get_rotation_matrix(alpha, beta, gamma, use_quaternion=False):
    if use_quaternion:
        cy = math.cos(gamma * 0.5)
        sy = math.sin(gamma * 0.5)
        cp = math.cos(beta * 0.5)
        sp = math.sin(beta * 0.5)
        cr = math.cos(alpha * 0.5)
        sr = math.sin(alpha * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return np.array([
            [w * w + x * x - y * y - z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, w * w - x * x + y * y - z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, w * w - x * x - y * y + z * z]
        ])
    else:
        Rx = np.array([[1, 0, 0],
                       [0, math.cos(alpha), math.sin(alpha)],
                       [0, -math.sin(alpha), math.cos(alpha)]])

        Ry = np.array([[math.cos(beta), 0, math.sin(beta)],
                       [0, 1, 0],
                       [-math.sin(beta), 0, math.cos(beta)]])

        Rz = np.array([[math.cos(gamma), math.sin(gamma), 0],
                       [-math.sin(gamma), math.cos(gamma), 0],
                       [0, 0, 1]])

        return np.dot(Rz, np.dot(Ry, Rx))


# Разные действия с моделью
def transform_model(v, vn, angles, translation, scale, use_quaternion=False):
    R = get_rotation_matrix(angles[0], angles[1], angles[2], use_quaternion)

    for i in range(len(v)):
        scaled = [v[i][0] * scale, v[i][1] * scale, v[i][2] * scale]
        rotated = np.dot(R, scaled)
        v[i] = rotated + translation

    for i in range(len(vn)):
        vn[i] = np.dot(R, vn[i])

    return v, vn



def draw_triangle(x0, y0, z0, x1, y1, z1, x2, y2, z2, n0, n1, n2, vt0, vt1, vt2, texture_array):
    global img_mat, z_buffer

    # Проекция
    x0_s = ax * x0 / (z0 + z_shift) + u0
    y0_s = ay * y0 / (z0 + z_shift) + v0
    x1_s = ax * x1 / (z1 + z_shift) + u0
    y1_s = ay * y1 / (z1 + z_shift) + v0
    x2_s = ax * x2 / (z2 + z_shift) + u0
    y2_s = ay * y2 / (z2 + z_shift) + v0

    xmin = int(max(0, min(x0_s, x1_s, x2_s)))
    xmax = int(min(width - 1, max(x0_s, x1_s, x2_s)))
    ymin = int(max(0, min(y0_s, y1_s, y2_s)))
    ymax = int(min(height - 1, max(y0_s, y1_s, y2_s)))

    y1_y2 = y1_s - y2_s
    x1_x2 = x1_s - x2_s
    x0_x2 = x0_s - x2_s
    y0_y2 = y0_s - y2_s

    denominator = (x0_x2 * y1_y2 - x1_x2 * y0_y2)
    if abs(denominator) < 0.000001:
        return

    inv_denominator = 1.0 / denominator

    z0_f = float(z0)
    z1_f = float(z1)
    z2_f = float(z2)

    light_x, light_y, light_z = 0.0, 0.0, 1.0
    i0 = n0[0] * light_x + n0[1] * light_y + n0[2] * light_z
    i1 = n1[0] * light_x + n1[1] * light_y + n1[2] * light_z
    i2 = n2[0] * light_x + n2[1] * light_y + n2[2] * light_z

    if vt0 is not None and vt1 is not None and vt2 is not None:
        u0_t, v0_t = vt0[0], vt0[1]
        u1_t, v1_t = vt1[0], vt1[1]
        u2_t, v2_t = vt2[0], vt2[1]
        has_texture = True
    else:
        has_texture = False

    # Основной цикл
    for y in range(ymin, ymax + 1):
        y_y2 = y - y2_s

        for x in range(xmin, xmax + 1):
            x_x2 = x - x2_s

            lambda0 = (x_x2 * y1_y2 * inv_denominator - y_y2 * x1_x2 * inv_denominator)
            lambda1 = (y_y2 * x0_x2 * inv_denominator - x_x2 * y0_y2 * inv_denominator)

            if lambda0 >= 0 and lambda1 >= 0:
                lambda2 = 1.0 - lambda0 - lambda1
                if lambda2 >= 0:
                    z = lambda0 * z0_f + lambda1 * z1_f + lambda2 * z2_f

                    if z < z_buffer[y, x]:
                        I = -(lambda0 * i0 + lambda1 * i1 + lambda2 * i2)

                        if I > 0:
                            I_scaled = I * 255.0

                            if has_texture and texture_array is not None:
                                u = lambda0 * u0_t + lambda1 * u1_t + lambda2 * u2_t
                                v = lambda0 * v0_t + lambda1 * v1_t + lambda2 * v2_t

                                tex_x = int(w_T * u)
                                tex_y = int(h_T * v)

                                if 0 <= tex_x < w_T and 0 <= tex_y < h_T:
                                    color = texture_array[tex_y, tex_x]
                                    r = (color[0] * I_scaled) / 255
                                    g = (color[1] * I_scaled) / 255
                                    b = (color[2] * I_scaled) / 255
                                    img_mat[y, x] = [r, g, b]
                            else:
                                intensity = int(I_scaled)
                                if intensity > 255:
                                    intensity = 255
                                img_mat[y, x] = [intensity, intensity, intensity]

                            z_buffer[y, x] = z


def render_model(v, vt, vn, f, texture_filename, angles, translation, scale, use_quaternion=False):
    global w_T, h_T, texture_array

    if texture_filename:
        texture_img = Image.open(texture_filename)
        texture_img = texture_img.convert('RGB')
        texture_array = np.array(ImageOps.flip(texture_img))
        w_T, h_T = texture_img.width, texture_img.height
    else:
        texture_array = None

    v, vn = transform_model(v, vn, angles, translation, scale, use_quaternion)

    for k in range(len(f)):
        x0 = v[f[k][0]][0]
        y0 = v[f[k][0]][1]
        z0 = v[f[k][0]][2]
        x1 = v[f[k][1]][0]
        y1 = v[f[k][1]][1]
        z1 = v[f[k][1]][2]
        x2 = v[f[k][2]][0]
        y2 = v[f[k][2]][1]
        z2 = v[f[k][2]][2]

        n = np.cross([x1 - x2, y1 - y2, z1 - z2], [x1 - x0, y1 - y0, z1 - z0])
        l = np.array([0, 0, 1])
        cos_angle = np.dot(n, l) / math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])

        if cos_angle < 0:
            n0 = vn[f[k][6]] if f[k][6] != -1 else [0, 0, 0]
            n1 = vn[f[k][7]] if f[k][7] != -1 else [0, 0, 0]
            n2 = vn[f[k][8]] if f[k][8] != -1 else [0, 0, 0]

            vt0 = vt[f[k][3]] if f[k][3] != -1 else None
            vt1 = vt[f[k][4]] if f[k][4] != -1 else None
            vt2 = vt[f[k][5]] if f[k][5] != -1 else None

            draw_triangle(x0, y0, z0, x1, y1, z1, x2, y2, z2, n0, n1, n2, vt0, vt1, vt2, texture_array)


print("Рендеринг первой модели")
v1, vt1, vn1, f1 = load_model('12221_Cat_v1_l3.obj')
render_model(v1, vt1, vn1, f1, 'Cat_diffuse.jpg',
             [math.radians(0), math.radians(150), math.radians(30)], [-0.01, -0.04, 10.0], 0.05, False)

print("Рендеринг второй модели")
v2, vt2, vn2, f2 = load_model('12268_banjofrog_v1_L3.obj')
render_model(v2, vt2, vn2, f2, '12268_banjofrog_diffuse.jpg',
             [math.radians(0), math.radians(200), math.radians(60)], [0.01, 0.4, 5.0], 0.2, False)

img = ImageOps.flip(Image.fromarray(img_mat, mode='RGB'))
img.save('cat_frog.png')
