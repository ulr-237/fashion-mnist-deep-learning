# Classification d'images de vêtements (Fashion-MNIST)

Exercice du cours de Deep Learning : choisir un dataset, l'explorer, préparer les données, comparer des architectures, tester le transfer learning et justifier les choix avec TensorBoard. Tout le travail a été fait dans Google Colab avec PyTorch.

## 1. Dataset

J'ai choisi Fashion-MNIST : 70 000 images de vêtements en niveaux de gris (28x28 pixels), réparties en 10 classes. Je l'ai pris parce qu'il est simple à comprendre et rapide à télécharger.

En l'explorant :
- les classes sont équilibrées (6000 images par classe dans le train) ;
- toutes les images ont la même taille ;
- il n'y a pas de noms de fichiers : les images sont identifiées par leur numéro.

Je n'ai donc pas trouvé de gros défaut de répartition ou de taille. Les limites que je retiens sont la faible résolution, l'absence de couleur et des classes qui se ressemblent (T-shirt, chemise, pull, manteau). [Ajouter ce que j'ai remarqué sur les images affichées.]

![Répartition des classes](images/repartition_classes.png)
![Exemples de chaque classe](images/exemples_classes.png)

## 2. Préprocessing

- **Découpage** : 54 000 images pour l'entraînement, 6 000 pour la validation, 10 000 pour le test (fourni par le dataset). Le test n'a été utilisé qu'une seule fois, à la fin.
- **Normalisation** : moyenne et écart-type calculés sur le train.
- **Augmentation** (train uniquement) : miroir horizontal et rotation de plus ou moins 10 degrés, pour que le modèle apprenne moins par cœur.

## 3. Comparaison d'architectures

Trois modèles entraînés dans les mêmes conditions (5 époques, optimiseur Adam, learning rate 0,001) :

| Modèle | Précision validation | Paramètres |
|---|---|---|
| MLP | 0,8733 | 235 146 |
| CNN simple | 0,8922 | 20 490 |
| CNN profond (BatchNorm + Dropout) | 0,9092 | 104 650 |

Le CNN profond est le meilleur. Le CNN simple, avec 11 fois moins de paramètres que le MLP, fait aussi mieux : les couches de convolution regardent les pixels voisins, alors que le MLP aplatit l'image et perd cette information. [Ajouter mon avis.]

## 4. Transfer learning

J'ai comparé un ResNet18 pré-entraîné sur ImageNet et le même ResNet18 sans pré-entraînement, pour isoler l'effet du transfer learning (3 époques, images 32x32, 15 000 images d'entraînement) :

| Modèle | Précision validation | Durée |
|---|---|---|
| ResNet18 pré-entraîné | 0,8793 | 670 s |
| ResNet18 sans pré-entraînement | 0,8223 | 659 s |

Le pré-entraînement apporte environ 5,7 points pour un temps d'entraînement quasi identique. Il est donc intéressant ici.

Mon premier essai avec images 64x64 et les 54 000 images d'entraînement a donné 0,9225 de précision en validation (0,91 dès la première époque), mais il a pris environ 2 h. C'est ce qui m'a poussé à réduire la taille et le nombre d'images pour les comparaisons. [Ajouter ce que j'ai vécu : session coupée, vérification du GPU, etc.]

Le ResNet18 à 64 px (0,9225) dépasse le CNN profond (0,9092) d'environ 1,3 point, mais il a environ 107 fois plus de paramètres (11,2 millions contre 104 650) et demande beaucoup plus de calcul.

## 5. Visualisation (TensorBoard)

![Accuracy](images/tensorboard_accuracy.png)
![Loss](images/tensorboard_loss.png)

[Décrire ce que je vois : quel modèle est le plus haut en précision de validation, si l'écart entre la perte d'entraînement et celle de validation grandit, si les courbes montent encore à la dernière époque.]

## 6. Résultat final

D'après la validation, le meilleur modèle est le ResNet18 pré-entraîné (64 px). Sur le jeu de test, il obtient **0,9173** de précision.

Précision par classe sur le test : Bag 98,9 %, Trouser 98,4 %, Sandal 98,1 %, Sneaker 97,2 %, Ankle boot 96,8 %, Pullover 91,8 %, Dress 90,4 %, Coat 83,2 %, T-shirt/top 82,7 %, Shirt 79,8 %. Les classes les plus difficiles sont celles qui se ressemblent visuellement.

![Résultats finaux](images/resultats_finaux.png)

**Mon choix** : [le ResNet pré-entraîné si je privilégie la précision ; le CNN profond si je privilégie la taille et la vitesse pour un gain de 1,3 point. Argumenter avec mes mots.]

## 7. Limites

- Un seul lancement par modèle : je n'ai pas mesuré la variabilité entre deux lancements.
- Seulement 5 époques (3 pour ResNet) : certaines courbes montaient encore à la fin.
- Je n'ai pas testé de ResNet sans pré-entraînement à 64 px avec toutes les images.
- Les durées du MLP et des CNN n'ont pas été relevées (modèles rechargés depuis Drive).

## 8. Reproduire

Ouvrir le notebook dans Google Colab (GPU recommandé), monter Google Drive et exécuter les cellules dans l'ordre. Les modèles déjà entraînés sont sauvegardés sur Drive et rechargés au lieu d'être ré-entraînés.

## Outils

PyTorch, torchvision, TensorBoard, Google Colab. [Si le règlement du cours le demande : J'ai utilisé Claude (IA) pour m'aider à comprendre le cours et à écrire le code. J'ai lancé les expériences moi-même et interprété les résultats.]
