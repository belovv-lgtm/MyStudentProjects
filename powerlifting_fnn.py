import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# КЛАСС ПРОСТОЙ НЕЙРОННОЙ СЕТИ
# ==========================================

class SimpleNeuralNetwork:
    """
    Многослойная нейронная сеть прямого распространения (FNN)
    Реализация на чистом NumPy без использования фреймворков
    """
    
    def __init__(self, layer_sizes):
        """
        Инициализация нейронной сети
        
        Parameters:
        -----------
        layer_sizes : list
            Список размеров слоев [вход, скрытый1, скрытый2, ..., выход]
            Например: [9, 32, 16, 2] - 9 входов, 2 скрытых слоя, 2 выхода
        """
        self.weights = []  # Список весовых матриц
        self.biases = []   # Список векторов смещений
        
        # Инициализация весов для каждого слоя
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization - помогает избежать затухания градиентов
            limit = np.sqrt(2.0 / layer_sizes[i])
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * limit
            b = np.zeros((1, layer_sizes[i+1]))  # Смещения инициализируем нулями
            
            self.weights.append(w)
            self.biases.append(b)
    
    def sigmoid(self, x):
        """
        Сигмоидальная функция активации
        Ограничивает значения в диапазоне (0, 1)
        """
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """
        Производная сигмоиды (нужна для обратного распространения)
        """
        return x * (1 - x)
    
    def forward(self, X):
        """
        Прямое распространение (forward propagation)
        Вычисляет выход сети для входных данных X
        
        Parameters:
        -----------
        X : ndarray
            Входные данные размера (m, n), где m - количество примеров
        
        Returns:
        --------
        ndarray : Выход сети (предсказания)
        """
        self.activations = [X]  # Сохраняем активации всех слоев
        current = X
        
        # Проходим по всем слоям
        for i in range(len(self.weights)):
            # Линейная комбинация: z = W·x + b
            z = current @ self.weights[i] + self.biases[i]
            # Применяем функцию активации
            current = self.sigmoid(z)
            # Сохраняем активацию для обратного распространения
            self.activations.append(current)
        
        return current
    
    def backward(self, X, y, learning_rate, class_weights=None):
        """
        Обратное распространение ошибки (backpropagation)
        Обновляет веса сети для минимизации ошибки
        
        Parameters:
        -----------
        X : ndarray
            Входные данные
        y : ndarray
            Ожидаемые выходы (one-hot encoding)
        learning_rate : float
            Скорость обучения (шаг градиентного спуска)
        class_weights : ndarray
            Веса классов для борьбы с дисбалансом
        """
        m = X.shape[0]  # Количество примеров в батче
        
        # Вычисляем ошибку на выходном слое
        # output - предсказания сети, y - правильные ответы
        output = self.activations[-1]
        delta = output - y  # Градиент функции потерь
        
        # Применяем веса классов (если заданы)
        # Это помогает сети лучше обучаться на миноритарном классе
        if class_weights is not None:
            delta = delta * class_weights
        
        # Проходим по всем слоям в обратном порядке
        for i in range(len(self.weights) - 1, -1, -1):
            # Вычисляем градиенты для весов и смещений
            # grad_w = (1/m) * A_prev.T · delta
            grad_w = self.activations[i].T @ delta / m
            # grad_b = (1/m) * sum(delta)
            grad_b = np.sum(delta, axis=0, keepdims=True) / m
            
            # Обновляем веса: w = w - lr * grad_w
            self.weights[i] -= learning_rate * grad_w
            self.biases[i] -= learning_rate * grad_b
            
            # Вычисляем ошибку для предыдущего слоя (если он есть)
            if i > 0:
                # Распространяем ошибку назад через веса
                delta = (delta @ self.weights[i].T) * self.sigmoid_derivative(self.activations[i])
    
    def train(self, X, y, epochs, learning_rate, batch_size, class_weights=None):
        """
        Обучение нейронной сети
        
        Parameters:
        -----------
        X : ndarray
            Обучающие данные
        y : ndarray
            Целевые метки (one-hot encoding)
        epochs : int
            Количество эпох обучения
        learning_rate : float
            Скорость обучения
        batch_size : int
            Размер мини-батча
        class_weights : ndarray
            Веса классов
        """
        print("Начало обучения...")
        
        for epoch in range(epochs):
            # Перемешиваем данные в начале каждой эпохи
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Обучение на мини-батчах
            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                # Прямое распространение
                self.forward(X_batch)
                # Обратное распространение и обновление весов
                self.backward(X_batch, y_batch, learning_rate, class_weights)
            
            # Выводим прогресс каждые 20 эпох
            if (epoch + 1) % 20 == 0:
                predictions = self.forward(X)
                acc = accuracy_score(np.argmax(y, axis=1), np.argmax(predictions, axis=1))
                print(f"Эпоха {epoch+1}/{epochs}, Точность: {acc:.4f}")

# ==========================================
# ФУНКЦИИ ПОДГОТОВКИ ДАННЫХ
# ==========================================

def load_and_prepare_data(filepath):
    """
    Загрузка и подготовка данных из CSV файла
    
    Parameters:
    -----------
    filepath : str
        Путь к файлу с данными
    
    Returns:
    --------
    X : ndarray
        Матрица признаков
    y : ndarray
        Вектор целевых меток (0 или 1)
    """
    print("Загрузка данных...")
    df = pd.read_csv(filepath)
    
    # Убираем дисквалификации и невалидные записи
    df = df[~df['Place'].isin(['DQ', 'G', 'NaN', ''])]
    df['Place'] = pd.to_numeric(df['Place'], errors='coerce')
    df = df.dropna(subset=['Place'])
    
    print(f"Всего записей после очистки: {df.shape[0]}")
    
    # Создаем целевую переменную: 1 если место <= 3 (призер), 0 иначе
    y = (df['Place'] <= 3).astype(int).values
    
    # Выбираем признаки для обучения
    features = ['Sex', 'Age', 'BodyweightKg', 'WeightClassKg', 
                'BestSquatKg', 'BestBenchKg', 'BestDeadliftKg', 
                'TotalKg', 'Wilks']
    
    X_df = df[features].copy()
    
    # Преобразуем все признаки в числовые
    for col in features:
        X_df[col] = pd.to_numeric(X_df[col], errors='coerce')
    
    # Заполняем пропущенные значения медианой
    for col in features:
        X_df[col] = X_df[col].fillna(X_df[col].median())
    
    # Кодируем пол: M=0, F=1
    X_df['Sex'] = X_df['Sex'].map({'M': 0, 'F': 1}).fillna(0)
    
    print(f"\nРаспределение классов:")
    print(f"  Призеры (Топ-3): {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")
    print(f"  Не призеры: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
    
    return X_df.values.astype(np.float32), y

def balance_dataset(X, y, target_samples=5000):
    """
    Балансировка датасета через undersampling мажоритарного класса
    
    Parameters:
    -----------
    X : ndarray
        Матрица признаков
    y : ndarray
        Вектор меток
    target_samples : int
        Целевое количество примеров для каждого класса
    
    Returns:
    --------
    X_balanced, y_balanced : ndarray
        Сбалансированные данные
    """
    print(f"\nБалансировка датасета...")
    
    # Находим индексы каждого класса
    idx_class_0 = np.where(y == 0)[0]  # Не призеры
    idx_class_1 = np.where(y == 1)[0]  # Призеры
    
    # Перемешиваем индексы
    np.random.seed(42)
    np.random.shuffle(idx_class_0)
    np.random.shuffle(idx_class_1)
    
    # Берем одинаковое количество примеров из каждого класса
    n_samples = min(target_samples, len(idx_class_0), len(idx_class_1))
    
    # Объединяем индексы
    balanced_idx = np.concatenate([idx_class_0[:n_samples], idx_class_1[:n_samples]])
    np.random.shuffle(balanced_idx)
    
    X_balanced = X[balanced_idx]
    y_balanced = y[balanced_idx]
    
    print(f"  После балансировки:")
    print(f"    Не призеры: {np.sum(y_balanced == 0)}")
    print(f"    Призеры: {np.sum(y_balanced == 1)}")
    
    return X_balanced, y_balanced

def train_test_split_stratified(X, y, test_size=0.2):
    """
    Стратифицированное разделение на обучающую и тестовую выборки
    Сохраняет пропорции классов в обеих выборках
    
    Parameters:
    -----------
    X : ndarray
        Матрица признаков
    y : ndarray
        Вектор меток
    test_size : float
        Доля тестовой выборки
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : ndarray
        Разделенные данные
    """
    np.random.seed(42)
    
    # Разделяем индексы по классам
    idx_class_0 = np.where(y == 0)[0]
    idx_class_1 = np.where(y == 1)[0]
    
    # Перемешиваем
    np.random.shuffle(idx_class_0)
    np.random.shuffle(idx_class_1)
    
    # Вычисляем количество примеров для тестовой выборки
    n_test_0 = int(len(idx_class_0) * test_size)
    n_test_1 = int(len(idx_class_1) * test_size)
    
    # Разделяем индексы
    test_idx = np.concatenate([idx_class_0[:n_test_0], idx_class_1[:n_test_1]])
    train_idx = np.concatenate([idx_class_0[n_test_0:], idx_class_1[n_test_1:]])
    
    # Перемешиваем
    np.random.shuffle(test_idx)
    np.random.shuffle(train_idx)
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def normalize_data(X_train, X_val, X_test):
    """
    Нормализация данных методом MinMax Scaling к диапазону [0, 1]
    
    Parameters:
    -----------
    X_train, X_val, X_test : ndarray
        Данные для нормализации
    
    Returns:
    --------
    Нормализованные данные
    """
    min_vals = X_train.min(axis=0)
    max_vals = X_train.max(axis=0)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1  # Избегаем деления на ноль
    
    X_train_norm = (X_train - min_vals) / range_vals
    X_val_norm = (X_val - min_vals) / range_vals
    X_test_norm = (X_test - min_vals) / range_vals
    
    return X_train_norm, X_val_norm, X_test_norm

def one_hot_encode(y, num_classes=2):
    """
    One-hot кодирование целевой переменной
    
    Parameters:
    -----------
    y : ndarray
        Вектор меток (0, 1, 2, ...)
    num_classes : int
        Количество классов
    
    Returns:
    --------
    ndarray : One-hot encoded матрица
    """
    return np.eye(num_classes)[y]

# ==========================================
# ФУНКЦИИ ОЦЕНКИ И ВИЗУАЛИЗАЦИИ
# ==========================================

def evaluate_model(y_true, y_pred):
    """
    Оценка качества модели и построение матрицы ошибок
    
    Parameters:
    -----------
    y_true : ndarray
        Истинные метки (one-hot)
    y_pred : ndarray
        Предсказания модели (вероятности)
    """
    # Преобразуем в классы
    y_true_classes = np.argmax(y_true, axis=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Вычисляем метрики
    acc = accuracy_score(y_true_classes, y_pred_classes)
    print(f"\n{'='*50}")
    print(f"РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
    print(f"{'='*50}")
    print(f"Общая точность (Accuracy): {acc:.4f} ({acc*100:.2f}%)")
    
    print(f"\nОтчет о классификации:")
    print(classification_report(y_true_classes, y_pred_classes, 
                                target_names=['Не призер (0)', 'Призер (1)']))
    
    # Матрица ошибок
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    
    print(f"\nНормализованная матрица ошибок:")
    print(f"{'':>15} | {'Предсказано 0':>14} | {'Предсказано 1':>14}")
    print("-" * 50)
    print(f"{'Реально 0':>15} | {cm_normalized[0,0]:>14.2f} | {cm_normalized[0,1]:>14.2f}")
    print(f"{'Реально 1':>15} | {cm_normalized[1,0]:>14.2f} | {cm_normalized[1,1]:>14.2f}")
    
    # Построение матрицы ошибок с помощью Matplotlib (без seaborn)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    plt.colorbar(label='Доля предсказаний')
    
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Не призер (0)', 'Призер (1)'], rotation=15, ha='right')
    plt.yticks(tick_marks, ['Не призер (0)', 'Призер (1)'])
    
    # Добавляем числовые значения в ячейки
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f'{cm_normalized[i, j]:.2f}', 
                    ha='center', va='center',
                    color='white' if cm_normalized[i, j] > 0.5 else 'black', 
                    fontsize=14, fontweight='bold')
    
    plt.ylabel('Истинный класс', fontsize=12)
    plt.xlabel('Предсказанный класс', fontsize=12)
    plt.title('Нормализованная матрица ошибок', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()
    
    return cm_normalized

# ==========================================
# ГЛАВНАЯ ФУНКЦИЯ
# ==========================================

def main():
    """
    Основная функция программы
    """
    print("="*60)
    print("ПРОГНОЗИРОВАНИЕ ПОПАДАНИЯ В ПРИЗОВУЮ ТРОЙКУ")
    print("Пауэрлифтинг - бинарная классификация")
    print("="*60)
    
    # 1. Загрузка данных
    X, y = load_and_prepare_data('test.csv')
    
    # 2. Балансировка данных (КРИТИЧЕСКИ ВАЖНО!)
    # Без балансировки модель будет предсказывать только мажоритарный класс
    X, y = balance_dataset(X, y, target_samples=5000)
    
    # 3. Разделение на выборки
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, test_size=0.2)
    X_train, X_val, y_train, y_val = train_test_split_stratified(X_train, y_train, test_size=0.15)
    
    print(f"\nРазмеры выборок:")
    print(f"  Обучающая: {X_train.shape[0]} примеров")
    print(f"  Валидационная: {X_val.shape[0]} примеров")
    print(f"  Тестовая: {X_test.shape[0]} примеров")
    print(f"  Количество признаков: {X_train.shape[1]}")
    
    # 4. Нормализация данных
    X_train, X_val, X_test = normalize_data(X_train, X_val, X_test)
    
    # 5. One-hot кодирование целевой переменной
    y_train_oh = one_hot_encode(y_train)
    y_val_oh = one_hot_encode(y_val)
    y_test_oh = one_hot_encode(y_test)
    
    # 6. Вычисление весов классов для борьбы с дисбалансом
    n_class_0 = np.sum(y_train == 0)
    n_class_1 = np.sum(y_train == 1)
    total = n_class_0 + n_class_1
    
    # Веса обратно пропорциональны количеству примеров
    weight_0 = total / (2 * n_class_0)
    weight_1 = total / (2 * n_class_1)
    class_weights = np.array([[weight_0, weight_1]])
    
    print(f"\nВеса классов: [{weight_0:.3f}, {weight_1:.3f}]")
    print("(Больший вес = важнее для обучения)")
    
    # 7. Создание нейронной сети
    # Архитектура: [9 входов, 32 нейрона, 16 нейронов, 2 выхода]
    input_size = X_train.shape[1]
    nn = SimpleNeuralNetwork([input_size, 32, 16, 2])
    
    print(f"\nАрхитектура сети: [{input_size} → 32 → 16 → 2]")
    
    # 8. Обучение сети
    nn.train(X_train, y_train_oh, 
             epochs=100,           # Количество эпох
             learning_rate=0.1,    # Скорость обучения
             batch_size=32,        # Размер мини-батча
             class_weights=class_weights)  # Веса классов
    
    # 9. Тестирование
    print("\n" + "="*50)
    print("ТЕСТИРОВАНИЕ НА НЕЗАВИСИМОЙ ВЫБОРКЕ")
    print("="*50)
    
    predictions = nn.forward(X_test)
    cm = evaluate_model(y_test_oh, predictions)
    
    # 10. Проверка на авторских данных
    print("\n" + "="*50)
    print("ПРОВЕРКА НА АВТОРСКИХ ДАННЫХ")
    print("="*50)
    
    custom_data = {
        'Sex': [0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        'Age': [25, 28, 40, 22, 30, 19, 35, 50, 24, 27],
        'BodyweightKg': [80.0, 60.0, 110.0, 55.0, 90.0, 70.0, 75.0, 85.0, 65.0, 100.0],
        'WeightClassKg': [83.0, 63.0, 120.0, 57.0, 93.0, 74.0, 76.0, 90.0, 67.5, 105.0],
        'BestSquatKg': [250, 140, 200, 100, 280, 150, 160, 180, 150, 220],
        'BestBenchKg': [160, 80, 120, 60, 180, 100, 90, 110, 85, 140],
        'BestDeadliftKg': [270, 160, 220, 120, 290, 180, 180, 200, 170, 240],
        'TotalKg': [680, 380, 540, 280, 750, 430, 430, 490, 405, 600],
        'Wilks': [480, 410, 280, 310, 460, 320, 420, 310, 430, 350]
    }
    # Истинные метки: 1 = призер, 0 = не призер
    custom_y_true = [1, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    
    custom_X = pd.DataFrame(custom_data).values.astype(np.float32)
    
    # Нормализация авторских данных
    min_vals = X_train.min(axis=0)
    max_vals = X_train.max(axis=0)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1
    custom_X_norm = (custom_X - min_vals) / range_vals
    
    # Предсказание
    custom_pred = nn.forward(custom_X_norm)
    custom_pred_classes = np.argmax(custom_pred, axis=1)
    correct = np.sum(custom_pred_classes == custom_y_true)
    
    print(f"\nТочность на авторских данных: {correct}/10 ({correct*10}%)")
    print(f"\nДетальные результаты:")
    for i in range(10):
        status = "✓ Верно" if custom_pred_classes[i] == custom_y_true[i] else "✗ Неверно"
        pred_label = "Призер" if custom_pred_classes[i] == 1 else "Не призер"
        true_label = "Призер" if custom_y_true[i] == 1 else "Не призер"
        confidence = custom_pred[i, 1] * 100 if custom_pred_classes[i] == 1 else (1 - custom_pred[i, 1]) * 100
        
        print(f"  {i+1}. Wilks: {custom_data['Wilks'][i]:>4.0f}, "
              f"Total: {custom_data['TotalKg'][i]:>4.0f}кг → "
              f"Предсказано: {pred_label:<11} ({confidence:>5.1f}% ув.), "
              f"Реально: {true_label:<11} {status}")
    
    print("\n" + "="*60)
    print("РАБОТА ЗАВЕРШЕНА УСПЕШНО!")
    print("="*60)

if __name__ == '__main__':
    main()