import json
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
from PIL import Image, ImageDraw
import imageio
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

class PoseAnimationRAG:
    def __init__(self, db_path='poses_database.json'):
        # Загрузка базы данных поз
        with open(db_path, 'r', encoding='utf-8') as f:
            self.database = json.load(f)
        
        # Инициализация модели для эмбеддингов
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Создание эмбеддингов для всех описаний
        self.descriptions = [item['description'] for item in self.database]
        self.embeddings = self.model.encode(self.descriptions)
        
    def find_similar_poses(self, query, top_k=20):
        """Находит наиболее похожие позы по текстовому запросу"""
        query_embedding = self.model.encode([query])
        
        # Вычисление косинусного сходства
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Получение топ-k наиболее похожих поз
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        similar_poses = []
        for idx in top_indices:
            similar_poses.append({
                'pose': self.database[idx]['pose'],
                'description': self.database[idx]['description'],
                'similarity': similarities[idx]
            })
        
        return similar_poses
    
    def create_animation_frames(self, poses, fps=10, duration=3):
        """Создает кадры анимации на основе поз"""
        frames = []
        
        # Интерполяция между позами для плавной анимации
        interpolated_poses = self.interpolate_poses(poses, fps * duration)
        
        for pose in interpolated_poses:
            frame = self.draw_pose(pose)
            frames.append(frame)
        
        return frames
    
    def interpolate_poses(self, poses, num_frames):
        """Интерполяция между позами для плавной анимации"""
        if len(poses) == 1:
            return [poses[0]] * num_frames
        
        interpolated = []
        frames_per_pose = num_frames // len(poses)
        
        for i in range(len(poses) - 1):
            start_pose = poses[i]['pose']
            end_pose = poses[i + 1]['pose']
            
            for j in range(frames_per_pose):
                t = j / frames_per_pose
                interpolated_pose = self.interpolate_single_pose(start_pose, end_pose, t)
                interpolated.append(interpolated_pose)
        
        # Добавляем последнюю позу несколько раз для завершения анимации
        if len(interpolated) < num_frames:
            last_pose = poses[-1]['pose']
            while len(interpolated) < num_frames:
                interpolated.append(last_pose)
        
        return interpolated[:num_frames]
    
    def interpolate_single_pose(self, pose1, pose2, t):
        """Интерполяция между двумя позами с параметром t"""
        interpolated = {}
        
        for joint in pose1.keys():
            if joint in pose2:
                x1, y1 = pose1[joint]
                x2, y2 = pose2[joint]
                interpolated[joint] = [
                    int(x1 + (x2 - x1) * t),
                    int(y1 + (y2 - y1) * t)
                ]
            else:
                interpolated[joint] = pose1[joint]
        
        return interpolated
    
    def draw_pose(self, pose, img_size=(300, 400), scale_factor=3):
        """Рисует скелет человека на изображении"""
        img = Image.new('RGB', img_size, color='white')
        draw = ImageDraw.Draw(img)
        
        # Центрируем и масштабируем позу
        center_x, center_y = img_size[0] // 2, img_size[1] // 2
        
        # Соединения скелета
        connections = [
            ('Head', 'Torso'),
            ('Torso', 'RH'),
            ('Torso', 'LH'),
            ('Torso', 'RK'),
            ('Torso', 'LK')
        ]
        
        # Рисуем соединения
        for joint1, joint2 in connections:
            if joint1 in pose and joint2 in pose:
                x1, y1 = self.transform_coordinates(pose[joint1], center_x, center_y, scale_factor)
                x2, y2 = self.transform_coordinates(pose[joint2], center_x, center_y, scale_factor)
                draw.line([(x1, y1), (x2, y2)], fill='black', width=3)
        
        # Рисуем суставы
        for joint, coord in pose.items():
            x, y = self.transform_coordinates(coord, center_x, center_y, scale_factor)
            draw.ellipse([(x-5, y-5), (x+5, y+5)], fill='red')
        
        return img
    
    def transform_coordinates(self, coord, center_x, center_y, scale_factor=3):
        """Трансформирует координаты позы в координаты изображения"""
        x, y = coord
        return int(center_x + x * scale_factor), int(center_y - y * scale_factor)
    
    def create_gif(self, frames, output_path='animation.gif', fps=10):
        """Создает GIF анимацию из кадров"""
        imageio.mimsave(output_path, frames, fps=fps)
        return output_path

def generate_dance_animation(query, db_path='poses_database.json', output='dance_animation.gif'):
    """Основная функция для генерации анимации по текстовому запросу"""
    
    # Создаем систему
    system = PoseAnimationRAG(db_path)
    
    # Находим похожие позы
    print(f"Поиск поз по запросу: '{query}'")
    similar_poses = system.find_similar_poses(query, top_k=15)
    
    print(f"Найдено {len(similar_poses)} похожих поз")
    for i, pose in enumerate(similar_poses[:5]):
        print(f"  {i+1}. {pose['description']} (сходство: {pose['similarity']:.3f})")
    
    # Создаем кадры анимации
    print("Создание анимации...")
    frames = system.create_animation_frames(similar_poses, fps=10, duration=4)
    
    # Сохраняем GIF
    print(f"Сохранение GIF: {output}")
    system.create_gif(frames, output, fps=10)
    
    return output

# Расширенная функция для поиска поз Макарены
def find_macarena_poses():
    """Специальная функция для поиска поз Макарены"""
    
    system = PoseAnimationRAG()
    
    # Ключевые слова для поиска поз Макарены
    keywords = [
        "руки вперед Макарена",
        "руки на затылке Макарена",
        "руки на ушах Макарена",
        "руки на бедрах Макарена",
        "руки вверх Макарена",
        "руки вытянуты вперед Макарена"
    ]
    
    all_poses = []
    for keyword in keywords:
        poses = system.find_similar_poses(keyword, top_k=3)
        all_poses.extend(poses)
    
    # Убираем дубликаты
    unique_poses = []
    seen_descriptions = set()
    
    for pose in all_poses:
        desc = pose['description']
        if desc not in seen_descriptions:
            seen_descriptions.add(desc)
            unique_poses.append(pose)
    
    return unique_poses

# Использование с Ollama для генерации последовательности поз
def generate_dance_with_ollama(query, num_poses=15):
    """Использует Ollama для генерации последовательности поз танца"""
    
    system = PoseAnimationRAG()
    
    # Формируем запрос к Ollama
    prompt = f"""
    Создай последовательность из {num_poses} поз для танца "{query}".
    Для каждой позы опиши положение:
    - Руки (высоко, средне, низко, в стороны, вперед, на поясе и т.п. и т.д.)
    - Ноги (широко, узко, согнуты, прямые и т.д.)
    - Корпус (прямой, наклонен, повернут)
    
    Ответ должен быть в формате JSON массива с описаниями поз.
    """
    
    try:
        response = requests.post('http://localhost:11434/api/generate', 
                               json={
                                   "model": "llama3.2",
                                   "prompt": prompt,
                                   "stream": False
                               })
        poses_description = response.json()['response']
        
        # Парсим описание поз и находим соответствующие в базе
        # Для простоты используем базовый метод поиска
        return system.find_similar_poses(query, top_k=num_poses)
        
    except Exception as e:
        print(f"Ошибка при использовании Ollama: {e}")
        return system.find_similar_poses(query, top_k=num_poses)

# Основная функция для создания анимации танца Макарена
def create_macarena_dance(output_file='macarena_dance.gif'):
    """Создает анимацию танца Макарена"""
    
    print("Поиск поз для танца Макарена...")
    
    # Создаем систему RAG
    system = PoseAnimationRAG()
    
    # Находим позы Макарены
    macarena_poses = find_macarena_poses()
    
    if not macarena_poses:
        # Если не найдены специальные позы, используем общий поиск
        macarena_poses = system.find_similar_poses("танец макарена руки вверх", top_k=20)
    
    # Сортируем позы по сходству
    macarena_poses.sort(key=lambda x: x['similarity'], reverse=True)
    
    print(f"Найдено {len(macarena_poses)} поз для анимации")
    
    # Создаем анимацию
    print("Создание анимации...")
    
    # Создаем кадры с интерполяцией
    frames = system.create_animation_frames(macarena_poses, fps=12, duration=4)
    
    print(f"Сохранение GIF: {output_file}")
    system.create_gif(frames, output_file, fps=12)
    
    print("Анимация создана успешно!")
    
    return output_file

# Функция для просмотра результатов
def view_animation_info(gif_path):
    import os
    
    if os.path.exists(gif_path):
        file_size = os.path.getsize(gif_path) / 1024  # KB
        print(f"Файл: {gif_path}")
        print(f"Размер: {file_size:.1f} KB")
        print("Анимация готова к просмотру")
    else:
        print("Файл не найден")

# Пример использования
if __name__ == "__main__":
    # Создание анимации танец макарена
    print("=" * 50)
    print("Танец Макарена")
    print("=" * 50)
    
    # Генерация анимации
    gif_path = create_macarena_dance('macarena_dance.gif')
    
    # Информация о созданной анимации
    view_animation_info(gif_path)
    
    print("\nДля создания другой анимации используйте:")
    print("create_macarena_dance('my_dance.gif')")