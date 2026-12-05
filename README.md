# Rozpoznawanie chorób liści w warunkach rzeczywistych

Wizja Komputerowa: Nicole Sengebuch (193566), Adrian Meredyk (193240).

**Pytanie badawcze:** ile zdjęć terenowych na klasę potrzeba, żeby model uczony na PlantVillage
działał w rzeczywistych warunkach, i czy transformery potrzebują ich mniej niż CNN?

## Instalacja

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest

## Dane (nie trafiają do gita)

    git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/PlantVillage-Dataset
    git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/PlantDoc-Dataset

Na Windowsie klonowanie może się nie udać przez znaki w nazwach plików; wtedy użyjcie Colaba lub WSL.

Własne zdjęcia: `data/own/<nazwa klasy z src/classes.py>/zdjecie.jpg`.
Dla każdego zapiszcie w `data/own/sources.csv` adres źródła, licencję i datę pobrania.
Przed testami: `python -m scripts.check_duplicates` (PlantDoc też pochodzi z internetu).

## Eksperymenty

    # 1. trening na PlantVillage
    python -m scripts.train --model efficientnet_b0
    # 2. punkt wyjścia: bez douczania, test w terenie
    python -m scripts.evaluate --checkpoint runs/efficientnet_b0_pv_s0.pt
    # (opcjonalnie) ten sam model na PlantVillage
    python -m scripts.evaluate --checkpoint runs/efficientnet_b0_pv_s0.pt --dataset plantvillage --test data/PlantVillage-Dataset/raw/color
    # 3. douczanie
    python -m scripts.finetune --checkpoint runs/efficientnet_b0_pv_s0.pt --mode linear --shots 5
    # 4. test z zakłóceniami
    python -m scripts.evaluate --checkpoint runs/efficientnet_b0_linear_k5_s0.pt --corruptions
    # 5. własne zdjęcia
    python -m scripts.evaluate --checkpoint runs/efficientnet_b0_linear_k5_s0.pt --dataset own --test data/own
    # 6. aplikacja (próg z kroku 4)
    python app.py runs/efficientnet_b0_linear_k5_s0.pt --threshold 0.7

Modele: `resnet50`, `efficientnet_b0`, `mobilenetv3`, `swin_tiny`, `dinov2_small`.
Tryby: `linear`, `full`, `lora` (tylko `swin_tiny` i `dinov2_small`).
Plan: k = 1, 5, 10, 0 (wszystkie), najlepiej 3 seedy (`--seed` w kroku 1 i 3).

## Ograniczenia do opisania w raporcie

- Używamy 27 klas wspólnych dla obu zbiorów, więc wyniki nie są porównywalne z pracami na 38 klasach.
- PlantVillage dzielimy losowo po zdjęciach; ujęcia tego samego liścia mogą trafić do obu części,
  więc wynik "laboratoryjny" może być zawyżony.
- Model zawsze wybiera jedną z 27 klas. Próg pewności nie gwarantuje wykrycia obcej rośliny.
- PlantDoc bywa błędnie oznaczony; warto przejrzeć zdjęcia i pomyłki.

## Podział prac (propozycja)

- Osoba 1: dane, CNN, trening na PlantVillage, własna baza (połowa klas).
- Osoba 2: transformery i LoRA, zakłócenia, aplikacja, własna baza (druga połowa).
- Razem: analiza wyników i raport.

**Uwaga do pytania "ile zdjęć":** poza k zdjęciami treningowymi używamy walidacji (ok. 20% PlantDoc train)
do wyboru epoki i progu. Trzeba to napisać w raporcie, bo to też są oznaczone zdjęcia terenowe.
