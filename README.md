# Classification d'images de vêtements (Fashion-MNIST)

Exercice du cours de Deep Learning : choisir un dataset, l'explorer, préparer les données, comparer des architectures, tester le transfer learning et justifier les choix avec TensorBoard. Tout le travail a été fait dans Google Colab avec PyTorch.

Notebook : [fashion-mnist-deep-learning.ipynb](fashion-mnist-deep-learning.ipynb)
[Ouvrir dans Colab](https://colab.research.google.com/github/ulr-237/fashion-mnist-deep-learning/blob/main/fashion-mnist-deep-learning.ipynb)

**Résultat en une phrase :** le meilleur modèle est un ResNet18 pré-entraîné qui atteint 0,9173 de précision sur le jeu de test, mais un petit CNN de 100 000 paramètres n'est qu'à environ 1,3 point de lui en validation.

## 1. Dataset

J'ai choisi Fashion-MNIST : 70 000 images de vêtements en niveaux de gris (28x28 pixels), réparties en 10 classes. Je l'ai pris parce qu'il est simple à comprendre et rapide à télécharger.

En l'explorant :
- les classes sont équilibrées (6000 images par classe dans le train) ;
- toutes les images ont la même taille ;
- il n'y a pas de noms de fichiers : les images sont identifiées par leur numéro dans le dataset.

Je n'ai donc pas trouvé de défaut de répartition ou de taille. Les limites que je retiens sont la faible résolution, l'absence de couleur et des classes qui se ressemblent : à 28x28 pixels, T-shirt, chemise, pull et manteau sont difficiles à distinguer, et les résultats par classe (partie 6) le confirment.

![Répartition des classes](images/repartition_classes.png)
![Exemples de chaque classe](images/exemples_classes.png)

## 2. Préprocessing

- **Découpage** : 54 000 images pour l'entraînement, 6 000 pour la validation, 10 000 pour le test (fourni par le dataset). Le test n'a été utilisé qu'une seule fois, à la fin, pour ne pas choisir le modèle d'après lui.
- **Normalisation** : moyenne et écart-type calculés sur le train. Pour le ResNet pré-entraîné, j'ai utilisé la normalisation d'ImageNet, que ce modèle attend.
- **Augmentation** (train uniquement) : miroir horizontal et rotation de plus ou moins 10 degrés, pour que le modèle apprenne moins par cœur. Je ne l'ai pas appliquée à la validation ni au test, qui doivent rester inchangés.

## 3. Comparaison d'architectures

Trois modèles entraînés dans les mêmes conditions (5 époques, optimiseur Adam, learning rate 0,001) :

| Modèle | Précision validation | Paramètres |
|---|---|---|
| MLP | 0,8733 | 235 146 |
| CNN simple | 0,8922 | 20 490 |
| CNN profond (BatchNorm + Dropout) | 0,9092 | 104 650 |

Le CNN profond est le meilleur des trois. Le CNN simple, avec 11 fois moins de paramètres que le MLP, fait aussi mieux : les couches de convolution regardent les pixels voisins, alors que le MLP aplatit l'image et perd cette information. Cela montre que la taille du modèle compte moins que son adaptation aux images.

## 4. Transfer learning

J'ai comparé un ResNet18 pré-entraîné sur ImageNet et le même ResNet18 sans pré-entraînement, pour isoler l'effet du transfer learning (3 époques, images 32x32, 15 000 images d'entraînement) :

| Modèle | Précision validation | Durée |
|---|---|---|
| ResNet18 pré-entraîné | 0,8793 | 670 s |
| ResNet18 sans pré-entraînement | 0,8223 | 659 s |

Le pré-entraînement apporte environ 5,7 points pour un temps d'entraînement quasi identique : il est clairement intéressant quand on a peu d'images, et de petite taille.

Mon premier essai, avec des images 64x64 et les 54 000 images d'entraînement, a donné 0,9225 de précision en validation (0,91 dès la première époque), mais il a duré environ 2 h. Pendant cet essai, la session Colab s'est arrêtée de charger. J'ai alors sauvegardé les modèles et le dataset sur Google Drive pour ne plus tout recharger à chaque session, et j'ai réduit la taille (32 px) et le nombre d'images (15 000) pour les comparaisons suivantes.

Le ResNet18 à 64 px (0,9225) dépasse le CNN profond (0,9092) d'environ 1,3 point, mais il a environ 107 fois plus de paramètres (11,2 millions contre 104 650) et demande beaucoup plus de calcul.

## 5. Visualisation (TensorBoard)

![Accuracy](images/tensorboard_accuracy.png)
![Loss](images/tensorboard_loss.png)

Ce que je lis sur les courbes :
- Pour les trois premiers modèles (5 époques), l'ordre est le même du début à la fin : CNN profond, puis CNN simple, puis MLP. En validation, les précisions finales sont 0,9092, 0,8922 et 0,8733.
- Les courbes de validation continuent de monter (précision) et de descendre (perte) jusqu'à la dernière époque : le surapprentissage n'est pas visible et les modèles auraient probablement gagné quelques points avec plus d'époques.
- La précision de validation est plus haute que celle d'entraînement (par exemple 0,9092 contre 0,894 pour le CNN profond), et la perte de validation est plus basse. Cela s'explique par l'augmentation et le Dropout, actifs seulement pendant l'entraînement : pendant l'entraînement le modèle voit des images déformées, alors qu'en validation les images sont propres.
- Les ResNet n'ont que 3 points sur les courbes (3 époques). Le ResNet pré-entraîné est la courbe la plus haute dès la première époque, alors que le ResNet sans pré-entraînement est plus irrégulier en validation et finit à 0,8223.

## 6. Résultat final

D'après la validation, le meilleur modèle est le ResNet18 pré-entraîné (64 px). Sur le jeu de test, il obtient **0,9173** de précision, légèrement sous sa validation (0,9225).

Précision par classe sur le test : Bag 98,9 %, Trouser 98,4 %, Sandal 98,1 %, Sneaker 97,2 %, Ankle boot 96,8 %, Pullover 91,8 %, Dress 90,4 %, Coat 83,2 %, T-shirt/top 82,7 %, Shirt 79,8 %. Les classes les plus difficiles sont celles qui se ressemblent visuellement.

![Résultats finaux](images/resultats_finaux.png)

**Mon choix :** je retiens le ResNet18 pré-entraîné si la précision est la priorité. Si on tient compte de la taille et du temps de calcul, le CNN profond est le meilleur compromis : il perd environ 1,3 point en validation mais a 107 fois moins de paramètres et s'entraîne bien plus vite.

## 7. Limites

- Un seul lancement par modèle : je n'ai pas mesuré la variabilité entre deux lancements, donc un écart de moins d'un point n'est pas forcément significatif.
- Seulement 5 époques (3 pour les ResNet) : plusieurs courbes montaient encore à la fin.
- Le ResNet à 32 px / 15 000 images n'est pas comparable au CNN profond (autre taille, moins de données). Je n'ai pas non plus testé de ResNet sans pré-entraînement à 64 px avec toutes les images.
- Les durées du MLP, des CNN et du ResNet à 64 px n'ont pas été relevées dans le tableau final (modèles rechargés depuis Drive). La durée de 2 h du ResNet à 64 px est une estimation.

## 8. Reproduire

Ouvrir le notebook dans Google Colab (avec GPU), monter Google Drive et exécuter les cellules dans l'ordre. Les modèles entraînés sont sauvegardés sur Drive et rechargés au lieu d'être ré-entraînés.

## Outils

PyTorch, torchvision, TensorBoard, Google Colab. J'ai utilisé Claude (IA) pour m'aider à comprendre le cours et à écrire le code. J'ai lancé les expériences moi-même et interprété les résultats.
