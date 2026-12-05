"""Wspólne klasy PlantVillage i PlantDoc."""

# (folder w PlantVillage, folder w PlantDoc)
PAIRS = [
    ("Apple___Apple_scab", "Apple Scab Leaf"),
    ("Apple___healthy", "Apple leaf"),
    ("Apple___Cedar_apple_rust", "Apple rust leaf"),
    ("Pepper,_bell___healthy", "Bell_pepper leaf"),
    ("Pepper,_bell___Bacterial_spot", "Bell_pepper leaf spot"),
    ("Blueberry___healthy", "Blueberry leaf"),
    ("Cherry_(including_sour)___healthy", "Cherry leaf"),
    ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn Gray leaf spot"),
    # Założenie: "Corn leaf blight" z PlantDoc = Northern Leaf Blight. Sprawdźcie zdjęcia.
    ("Corn_(maize)___Northern_Leaf_Blight", "Corn leaf blight"),
    ("Corn_(maize)___Common_rust_", "Corn rust leaf"),
    ("Peach___healthy", "Peach leaf"),
    ("Potato___Early_blight", "Potato leaf early blight"),
    ("Potato___Late_blight", "Potato leaf late blight"),
    ("Raspberry___healthy", "Raspberry leaf"),
    ("Soybean___healthy", "Soyabean leaf"),
    ("Squash___Powdery_mildew", "Squash Powdery mildew leaf"),
    ("Strawberry___healthy", "Strawberry leaf"),
    ("Tomato___Early_blight", "Tomato Early blight leaf"),
    ("Tomato___Septoria_leaf_spot", "Tomato Septoria leaf spot"),
    ("Tomato___healthy", "Tomato leaf"),
    ("Tomato___Bacterial_spot", "Tomato leaf bacterial spot"),
    ("Tomato___Late_blight", "Tomato leaf late blight"),
    ("Tomato___Tomato_mosaic_virus", "Tomato leaf mosaic virus"),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato leaf yellow virus"),
    ("Tomato___Leaf_Mold", "Tomato mold leaf"),
    ("Grape___healthy", "grape leaf"),
    ("Grape___Black_rot", "grape leaf black rot"),
]

# Nazwa klasy w projekcie = nazwa folderu z PlantVillage
CLASSES = [pv for pv, _ in PAIRS]


def folder_map(dataset):
    """Mapa: nazwa folderu w danym zbiorze -> indeks klasy."""
    if dataset == "plantvillage":
        return {pv: i for i, (pv, _) in enumerate(PAIRS)}
    if dataset == "plantdoc":
        return {pd: i for i, (_, pd) in enumerate(PAIRS)}
    if dataset == "own":  # własne zdjęcia: foldery nazwane jak w PlantVillage
        return {name: i for i, name in enumerate(CLASSES)}
    raise ValueError(f"nieznany zbiór: {dataset}")
