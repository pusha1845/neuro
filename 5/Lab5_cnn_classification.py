import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import AlexNet_Weights # Для исправления предупреждений

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def main():
    # 1. Весь код, который выполняет действия, переносим внутрь функции main
    data_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        root="C:/Users/petri/OneDrive/Рабочий стол/neuro_labbs-main/5/data/train", transform=data_transforms)
    test_dataset = torchvision.datasets.ImageFolder(
        root='C:/Users/petri/OneDrive/Рабочий стол/neuro_labbs-main/5/data/test', transform=data_transforms)

    class_names = train_dataset.classes
    batch_size = 25

    # DataLoader с num_workers > 0 ОБЯЗАТЕЛЬНО должен быть под защитой main
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # Исправляем предупреждение (используем weights вместо pretrained)
    net = torchvision.models.alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)

    for param in net.parameters():
        param.requires_grad = False

    num_classes = 3
    new_classifier = net.classifier[:-1]
    new_classifier.add_module('fc', nn.Linear(4096, num_classes))
    net.classifier = new_classifier
    net = net.to(device)

    num_epochs = 15
    lossFn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)

    save_loss = []
    print("Начало обучения...")
    for epoch in range(num_epochs):
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            outputs = net(images)
            loss = lossFn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            save_loss.append(loss.item())
            if i % 100 == 0:
                print(f'Эпоха {epoch + 1} из {num_epochs} Ошибка: {loss.item()}')

    # (Далее идет ваш код для тестирования и вывода графиков)
    print("Обучение завершено.")
    plt.show()

# 2. Самая важная часть — запуск функции main с защитой
if __name__ == '__main__':
    main()