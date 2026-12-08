# ЛР 1 — построение куба

**Вариант № 12 — куб.** Индексированная модель содержит 8 вершин и 12 треугольников. Проекция и преобразования настраиваются в панели `Cube controls`.

Для сборки нужны компилятор с поддержкой C++20, CMake 3.22+ и Vulkan SDK с `glslc`. CMake скачает остальные зависимости при первой конфигурации.

Из корня репозитория запустите:

```sh
cmake -S . -B build-lab1
cmake --build build-lab1 --parallel
./build-lab1/vulkan-starter-app
```

При сборке через Visual Studio запускайте `vulkan-starter-app.exe` из подкаталога `Debug` или `Release`.
