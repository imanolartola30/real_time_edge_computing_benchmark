# Computer Vision and Explainable Deep Learning (Grad-CAM) for Steel Surface Defect Inspection

<details open>
<summary><b>Executive Summary (English)</b></summary>
<br>
This project develops an end-to-end Computer Vision, Explainable Deep Learning (XAI), and Edge Computing inspection system for hot-rolled steel strips using the real NEU Surface Defect Database (1,800 grayscale optical captures of 200&times;200 pixels across 6 balanced defect families and 1,800 Pascal VOC <code>.xml</code> ground-truth annotations):
<ul>
  <li><b>Optical Physics Audit &amp; Preprocessing:</b> Extracted four physical reflectance and directional Sobel gradient descriptors (<code>Mean_Reflectance</code>, <code>Contrast_Std</code>, <code>Edge_Energy</code>, and <code>Anisotropy_Ratio</code>) across all 1,800 images, revealing how rolling-mill mechanics shape each defect's directional signature (vertical orientation on <code>scratches</code> vs. horizontal bands on <code>rolled-in_scale</code>), and built a clean stratified 70/15/15 split resized to 64&times;64 matrices.</li>
  <li><b>Tabular ML vs. 2D CNN Classification:</b> Benchmarked a baseline Random Forest trained on the 4 optical descriptors (95.19% Accuracy / 95.20% Macro F1) against a custom 3-block 2D Convolutional Neural Network (<code>SteelDefectCNN</code>) trained with PyTorch and flip data augmentation, reaching 97.04% Test Accuracy and Macro F1 (only 8 errors out of 270 blind images, with 100% F1-Score on <code>patches</code> and <code>rolled-in_scale</code>).</li>
  <li><b>Grad-CAM Explainability &amp; Blind XML Audit:</b> Implemented Grad-CAM from scratch on the final convolutional block and audited all 270 blind Test heatmaps against human inspectors' <code>.xml</code> bounding boxes (never seen during training). Achieved 66.67% overall Pointing Game Accuracy vs. a 39.28% random baseline, reaching 80.00% on narrow <code>scratches</code> (&gt;4&times; better than random) and 91.11% on <code>patches</code>, while uncovering a hidden background shortcut on <code>inclusion</code> (13.33% Pointing Game despite 97.8% Recall).</li>
  <li><b>CPU Edge Computing &amp; Interactive Streamlit App:</b> Benchmarked the compact 2.10 MB model (548,710 parameters) on a standard CPU without a GPU, reaching 47.3 m/s (<code>CNN Only</code>), 81.5 m/s (<code>CNN Batch of 16</code>), and 24.3 m/s even with batched <code>CNN + Grad-CAM</code>, surpassing the 20 m/s hot-rolling mill threshold, and deployed the full workflow in an interactive Streamlit plant inspection web app.</li>
</ul>
</details>

<details>
<summary><b>Resumen Ejecutivo (Castellano)</b></summary>
<br>
Este proyecto desarrolla un sistema integral de Visión Artificial, Deep Learning Explicable (XAI) y Edge Computing para la inspección superficial de chapa de acero laminado en caliente utilizando el dataset real NEU Surface Defect Database (1.800 capturas ópticas en escala de grises de 200&times;200 píxeles en 6 familias equilibradas de defectos y 1.800 anotaciones <code>.xml</code> en formato Pascal VOC):
<ul>
  <li><b>Auditoría de Física Óptica y Preprocesado:</b> Extracción de cuatro descriptores físicos de reflectancia y gradientes direccionales de Sobel (<code>Mean_Reflectance</code>, <code>Contrast_Std</code>, <code>Edge_Energy</code> y <code>Anisotropy_Ratio</code>) sobre las 1.800 imágenes, demostrando cómo la mecánica de laminación marca la dirección de cada defecto (vertical en <code>scratches</code> frente a horizontal en <code>rolled-in_scale</code>), y partición estratificada 70/15/15 reescalada a matrices de 64&times;64.</li>
  <li><b>ML Tabular frente a CNN 2D:</b> Comparativa entre un modelo base Random Forest entrenado con los 4 descriptores ópticos (95,19% de Accuracy / 95,20% de Macro F1) y una Red Neuronal Convolucional 2D propia de 3 bloques (<code>SteelDefectCNN</code>) entrenada en PyTorch con <i>data augmentation</i>, logrando un 97,04% de Accuracy y Macro F1 en Test (solo 8 errores en 270 imágenes ciegas y 100% de F1-Score en <code>patches</code> y <code>rolled-in_scale</code>).</li>
  <li><b>Explicabilidad Grad-CAM y Auditoría Ciega con XML:</b> Implementación de Grad-CAM desde cero sobre el último bloque convolucional y validación cuantitativa de los 270 mapas de calor de Test frente a las cajas <code>.xml</code> marcadas por inspectores humanos (nunca vistas durante el entrenamiento). Se obtiene un 66,67% global en el Pointing Game frente al 39,28% del azar, destacando 80,00% en <code>scratches</code> (&gt;4&times; mejor que el azar) y 91,11% en <code>patches</code>, y descubriendo un atajo de fondo oculto en <code>inclusion</code> (13,33% de localización pese a su 97,8% de Recall).</li>
  <li><b>Edge Computing en CPU y App Interactiva en Streamlit:</b> Evaluación de latencia del modelo compacto de 2,10 MB (548.710 parámetros) en una CPU estándar sin GPU, alcanzando velocidades de chapa de hasta 47,3 m/s (<code>CNN Only</code>), 81,5 m/s (<code>CNN Batch of 16</code>) y 24,3 m/s incluso con <code>CNN + Grad-CAM</code> en lotes de 16, superando el umbral industrial de 20 m/s, e integración final en una aplicación web interactiva en Streamlit.</li>
</ul>
</details>

<details>
<summary><b>Laburpena (Euskara)</b></summary>
<br>
Proiektu honek Ikusmen Artifizialeko, Deep Learning-eko (XAI) eta Edge Computing-eko ikuskapen-sistema integral bat garatzen du beroan laminatutako altzairuzko xafletarako, NEU Surface Defect Database datu-multzo erreala erabiliz ( 1.800 irudi 200&times;200 pixeleko gris-eskalako 6 akats-taldetan banatuta eta Pascal VOC formatuko 1.800 <code>.xml</code> anotazioak):
<ul>
  <li><b>Fisika Optikoaren Ikuskaritza eta Aurreprozesaketa:</b> Erreflektantzia eta Sobel-en norabide-gradienteetako lau deskribatzaile fisiko (<code>Mean_Reflectance</code>, <code>Contrast_Std</code>, <code>Edge_Energy</code> eta <code>Anisotropy_Ratio</code>) kalkulatu dira 1.800 irudietan, laminazio mekanikak akats bakoitzaren norabidea nola zehazten duen erakutsiz (bertikala <code>scratches</code>-etan eta horizontala <code>rolled-in_scale</code>-etan), eta 64&times;64 matrizetara eskalatutako 70/15/15 zatiketa estratifikatua sortu da.</li>
  <li><b>ML Tabularra vs. 2D CNN Sailkapena:</b> 4 aldagai optikoekin entrenatutako Random Forest ereduaren (% 95,19ko Accuracy-a / % 95,20ko Macro F1-a) eta PyTorch-en <i>data augmentation</i>-ekin entrenatutako 3 blokeko 2D Sare Neuronal Konboluzionalaren (<code>SteelDefectCNN</code>) arteko konparazioa, Test multzoan % 97,04ko Accuracy-a eta Macro F1-a lortuz (8 akats soilik 270 iruditan, eta % 100eko F1-Score-a <code>patches</code> eta <code>rolled-in_scale</code> klaseetan).</li>
  <li><b>Grad-CAM Azalgarritasuna eta XML Ikuskaritza Itsua:</b> Grad-CAM hutsetik inplementatu da azken bloke konboluzionalean, eta Test multzoko 270 bero-mapak giza ikuskatzaileek markatutako <code>.xml</code> kutxekin (entrenamenduan inoiz ikusi gabeak) egiaztatu dira. Orokorrean % 66,67ko Pointing Game zehaztasuna lortu da zoriaren % 39,28aren aurrean, % 80,00 <code>scratches</code> estuetan (zoria baino 4&times; hobea) eta % 91,11 <code>patches</code>-etan, eta <code>inclusion</code> klasean ezkutuko atzeko planoko lasterbide bat antzeman da (% 13,33ko lokalizazioa, % 97,8ko Recall-a izan arren).</li>
  <li><b>CPU Edge Computing eta Streamlit Web Aplikazioa:</b> 2,10 MB-ko (548.710 parametro) eredu arinaren abiadura CPU estandar batean (GPUrik gabe) neurtu da, 47,3 m/s (<code>CNN Only</code>), 81,5 m/s (<code>CNN Batch of 16</code>) eta 24,3 m/s (<code>CNN + Grad-CAM</code> 16ko loteetan) abiadurak lortuz, laminazio industrialaren 20 m/s-ko muga gaindituz, eta fluxu osoa Streamlit web aplikazio interaktibo batean integratu da.</li>
</ul>
</details>

---

## 1. Aims and goals
In the steelmaking industry, hot-rolled steel strips leave the rolling mill at very high speeds. As a result, it is almost impossible for human inspectors to visually check every strip and verify whether the surface is healthy or defective. Furthermore, traditional optical systems based on simple brightness thresholds often perform poorly and trigger a high rate of false alarms.

Although modern Convolutional Neural Networks (CNNs) can classify surface defects with high precision, plant engineers often do not trust them because they act as a "black box". Standard neural networks predict a defect category without explaining their choice or showing which exact part of the steel sheet contains the failure. In addition, industrial quality control requires a model that is fast enough to inspect strips in real time on the production line.

Therefore, the main objectives of this project are:
1. To physically and optically audit the six metallurgical defect families using reflectance profiles and directional Sobel gradients.
2. To compare classic Machine Learning models trained on tabular optical descriptors against a Deep Convolutional Neural Network (CNN).
3. To implement Grad-CAM heatmaps to locate the defect on the steel surface and validate these detections against the bounding boxes marked by human inspectors.
4. To evaluate real-time inference speed and build an interactive plant inspection web application.

## 2. Dataset and Optical Physics Audit
In this project, we use the [NEU Surface Defect Database](https://www.kaggle.com/datasets/rdsunday/neu-urface-defect-database) from *Kaggle*. This dataset contains two main folders. On the one hand, there are 1,800 grayscale optical captures ($200 \times 200$ pixels) evenly divided into 6 types of metallurgical surface defects:
- **Crazing:** networks of fine thermal micro-cracks on the steel surface.
- **Inclusion:** dark non-metallic dirt or slag bits stuck into the steel.
- **Patches:** large dark or bright oxidation spots.
- **Pitted surface:** clusters of tiny surface holes and craters.
- **Rolled-in scale:** oxide crusts crushed into the sheet by the rolling mill.
- **Scratches:** straight, bright mechanical scratches.

On the other hand, there are 1,800 `.xml` annotation files containing the ground-truth bounding-box coordinates for each image, which we will use in Section 4 to validate our Grad-CAM heatmaps.

All the data processing and optical analysis steps for this section are implemented in this [Jupyter Notebook](notebooks/EDA_optical_preprocessing.ipynb). First, we locate all image files and build a master DataFrame containing the image ID, the defect class name and numeric index (`0` to `5`), and the file path. We also verify that all images share a $200 \times 200$ resolution and that the dataset is perfectly balanced, with exactly 300 images per defect class.

### 2.1. Optical Physics & Directional Edge Signatures
Each $200 \times 200$ grayscale image can be represented as a matrix of pixel intensities ranging from `0` (black) to `255` (white). By normalizing these values (dividing by `255`), we obtain a surface reflectance matrix ranging from `0` (complete light absorption) to `1` (maximum light reflection).

Before applying Deep Learning, we extract four physical descriptors from each image:
- **Mean Reflectance:** The average brightness of the surface. It helps identify overall brightness anomalies (for instance, a large dark spot lowers the mean reflectance).
- **Optical Contrast:** The standard deviation of the pixel intensities. If the surface is uniform, the standard deviation remains small, whereas images combining very dark and very bright areas show a much higher contrast.
- **Sobel Edge Energy:** Using the `sobel` filter, we compute the spatial gradients to measure how sharply pixel intensities change horizontally ($G_x$, vertical edges) and vertically ($G_y$, horizontal edges). Their sum ($G_x + G_y$) measures the overall surface roughness and edge density. A surface full of tiny pits or cracks has a much higher edge energy than an isolated inclusion on smooth steel.
- **Directional Anisotropy Ratio:** The ratio between vertical and horizontal edge energies ($G_x / G_y$). A ratio close to `1` indicates no preferred direction. A ratio greater than `1` means vertical edges dominate over horizontal ones, while a ratio below `1` indicates that horizontal (transverse) edges predominate.

We compute these four metrics across all 1,800 images and add them to our summary table. Table 1 shows the average optical signature for each defect family:

**Table 1. Summary of optical and directional edge properties across the 6 defect classes.**
|   class_id | class_name      |   Mean_Reflectance |   Contrast_Std |   Edge_Energy |   Anisotropy_Ratio |
|-----------:|:----------------|-------------------:|---------------:|--------------:|-------------------:|
|          0 | crazing         |              0.553 |          0.114 |         0.448 |              1.066 |
|          1 | inclusion       |              0.417 |          0.051 |         0.075 |              1.299 |
|          2 | patches         |              0.520 |          0.213 |         0.376 |              1.176 |
|          3 | pitted_surface  |              0.693 |          0.105 |         0.212 |              1.194 |
|          4 | rolled-in_scale |              0.462 |          0.063 |         0.214 |              0.692 |
|          5 | scratches       |              0.373 |          0.085 |         0.117 |              1.588 |

Looking at the optical contrast, patches shows the highest standard deviation, as it combines large dark oxide spots with bright, reflective steel areas. Regarding edge energy, crazing and patches reach the highest values due to their dense micro-fissures and rough boundaries. In contrast, inclusion and scratches show the lowest edge energy because the defect covers only a small, localized fraction of the smooth steel sheet.

Finally, looking at the directional anisotropy ratio, scratches and inclusion reach the highest values ($> 1.0$), confirming that mechanical scratches and non-metallic inclusions are usually stretched vertically along the rolling direction as the rollers drag the material. Crazing remains very close to `1`, meaning its thermal cracks branch out equally in all directions. Conversely, rolled-in scale is the only class with a ratio clearly below `1`, because the oxide scale breaks and gets crushed into horizontal (transverse) bands as it passes through the rollers.

### 2.2. Visual Inspection & Cross-Sectional Reflectance Profiles
Figure 1 illustrates how an optical sensor reads each defect type. The top row displays a sample image for each defect class, while the bottom row plots the reflectance profile along the central pixel row ($Y = 100$, solid red line) together with the light-red shaded envelope representing the minimum and maximum reflectance of each pixel column:

![Optical Captures and Cross-Sectional Reflectance Profiles](img/neu_defect_samples_and_profiles.png)

Three clear optical patterns stand out in Figure 1:
1. In patches, the profile shows wide and abrupt drops in reflectance where the dark oxidation absorbs the light.
2. In scratches, the baseline reflectance stays relatively flat and dark until the scan crosses the scratch, producing a very sharp and narrow upward peak caused by the bright metallic reflection.
3. In crazing and pitted surface, both the central line and the shaded envelope display continuous high-frequency oscillations across the entire width of the X-axis.

### 2.3. Train / Validation / Test Sets
To conclude this section, we prepare the image sets that will feed our classification models in the next phase. Because training a neural network on $200 \times 200$ matrices ($40,000$ pixels per image) is computationally slow, we resize all captures to $64 \times 64$ normalized matrices ($4,096$ pixels). This resolution preserves the geometric shape of every defect while allowing much faster training and real-time inference.

We then apply a stratified split to divide the 1,800 images into three balanced subsets:
- **Training Set (70%):** Used to train the models.
- **Validation Set (15%):** Used to monitor learning progress and tune hyperparameters.
- **Test Set (15%):** Kept completely unseen for the final model evaluation and the Grad-CAM spatial audit.

Finally, we save the tabular optical descriptors in [`data/optical_features.csv`](data/optical_features.csv) and the processed $64 \times 64$ image tensors in [`data/neu_steel_dataset.npz`](data/neu_steel_dataset.npz).

## 3. Surface Defect Classification: Tabular ML vs. 2D CNN
In this section, we compare a classic Machine Learning model against a Deep Learning architecture in this [Jupyter Notebook](notebooks/defect_classification.ipynb). First, we train a model using the four tabular optical columns obtained in Section 2. While this approach is fast and accurate, it only looks at global image averages and has no spatial awareness of the geometric shape or location of the defect.

On the other hand, we build a 2D Convolutional Neural Network (CNN). Instead of using the four summary columns, we feed the complete $64 \times 64$ pixel matrix of each image into the network. By applying sequential convolutional filters, the CNN learns the 2D visual patterns of each defect family and classifies the images with even higher precision.

### 3.1. Baseline Random Forest
A Random Forest is an ensemble algorithm that builds $n$ decision trees in parallel and combines their predictions by majority vote to reduce variance and prevent overfitting. In our case, we use `n_estimators = 200`. Because our tabular dataset consists of four clean physical descriptors across six perfectly balanced classes, there is no need to restrict tree depth or tune additional hyperparameters to achieve strong generalization.

Note that although we divided the dataset into three subsets in Section 2, the Random Forest only uses the Training set to fit the trees and the Test set for final evaluation, as the Validation set is specifically reserved for monitoring the epoch-by-epoch learning of the CNN.

### 3.2. Convolutional Neural Network (CNN)
Before building the CNN architecture, we standardize all three image sets (`Train`, `Validation`, and `Test`) using the pixel mean and standard deviation computed exclusively on the Training set. Centering the pixel values around zero makes it much easier and faster for the neural network to learn visual patterns. In addition, we reshape our 3D arrays (number of images, rows, and columns) into 4D tensors `(N, 1, 64, 64)`, as `PyTorch` requires an explicit dimension for the color channel (`3` for RGB images, or `1` for grayscale images like ours).

#### 3.2.1. Model Architecture
With the image tensors ready, we build our `SteelDefectCNN` architecture, which consists of three convolutional blocks followed by a classification head:
1. **Convolutional Feature Extractor:** We start with a $64 \times 64$ matrix. The first block applies 16 convolutional filters (`Conv2d`) of size $3 \times 3$. Each filter acts as a small magnifying glass that learns to detect a different local pattern (vertical lines, horizontal edges, dark spots, etc.). Next, we apply batch normalization (`BatchNorm2d`) to keep the output values on a stable scale so the network can train smoothly. We then pass the values through a `ReLU` activation function, which converts all negative numbers to `0` and keeps only the positive activations. Finally, `MaxPool2d` takes the maximum value inside each $2 \times 2$ window, cutting the spatial dimensions in half.
2. **Progressive Spatial Compression:** After the first block, we have 16 feature maps of size $32 \times 32$. Passing them through the second convolutional block doubles the filters and halves the resolution again, resulting in 32 matrices of size $16 \times 16$. Repeating this process in the third block produces 64 feature maps of size $8 \times 8$.
3. **Classification Head:** We use `Flatten` to unroll those 64 matrices ($64 \times 8 \times 8$) into a single vector of $4,096$ numbers. A fully connected layer (`Linear`) connects these $4,096$ visual features to 128 intermediate neurons that summarize the image content. After applying `ReLU` and `Dropout(0.3)` (which randomly turns off 30% of the neurons during training so the network does not memorize the training photos), a final `Linear` layer transforms those 128 summary neurons into 6 output scores (*logits*), one for each defect class. The image is assigned to the defect class with the highest score.

#### 3.2.2. Model Training & Learning Curves
We train the CNN for 25 epochs, meaning the network passes through the entire training set 25 times to iteratively reduce its prediction error. During training, we also apply random horizontal and vertical flip *Data Augmentation*. Flipping the matrices prevents the model from memorizing exact pixel positions and reflects physical reality, since a surface defect (such as a scratch or oxidation patch) can appear in different orientations on the steel strip.

At the end of each epoch, we record the loss and accuracy on both the Training and Validation sets, saving the model weights that achieve the best Validation accuracy. Figure 2 shows the evolution of the training and validation learning curves:

![CNN Training and Validation Learning Curves](img/cnn_learning_curves.png)

Looking at the left chart (*Cross-Entropy Loss*), both the training and validation errors drop rapidly from around $1.0$ in the first epoch to below $0.10$ by the 15th epoch.

Looking at the right chart (*Classification Accuracy*), the validation accuracy crosses the $95\%$ threshold by the 9th epoch and converges smoothly between $97\%$ and $98\%$. Both curves evolve together without diverging, confirming that `Dropout(0.3)` and *Data Augmentation* successfully prevent overfitting.

### 3.3. Test Set Evaluation & Confusion Matrix
Once both models are trained, we evaluate them on the Test set. Table 2 summarizes the overall performance comparison:

**Table 2. Test set performance comparison: Tabular Random Forest vs. 2D CNN.**
| Model                           |   Test_Accuracy_% |   Macro_F1_% |
|:--------------------------------|------------------:|-------------:|
| 1. Random Forest                |             95.19 |        95.20 |
| 2. Convolutional Neural Network |             97.04 |        97.04 |

First, it is remarkable that the Random Forest achieves a 95.19% accuracy using only four summary variables, which strongly validates the physical quality of the optical and Sobel edge descriptors designed in Section 2.

However, the 2D Convolutional Neural Network performs even better, reaching 97.04% in both Test Accuracy and Macro F1-Score and reducing classification errors from 13 mistakes in the Random Forest down to only 8 mistakes in the CNN.

Because of this superior accuracy, and because the CNN preserves the 2D spatial structure needed to locate the exact defect area on the steel sheet, we select the Convolutional Neural Network as our primary model. To examine its behavior across each defect type, Table 3 reports the per-class Precision, Recall, and F1-Score on the Test set:

**Table 3. Per-class CNN performance on the unseen Test set (270 images).**
| Defect_Class    |   Precision |   Recall |   F1_Score |   Test_Samples |
|:----------------|------------:|---------:|-----------:|---------------:|
| crazing         |       0.957 |    1.000 |      0.978 |             45 |
| inclusion       |       0.898 |    0.978 |      0.936 |             45 |
| patches         |       1.000 |    1.000 |      1.000 |             45 |
| pitted_surface  |       0.976 |    0.911 |      0.943 |             45 |
| rolled-in_scale |       1.000 |    1.000 |      1.000 |             45 |
| scratches       |       1.000 |    0.933 |      0.966 |             45 |

The model classifies `patches` and `rolled-in_scale` perfectly, achieving 100% in Precision, Recall, and F1-Score (45/45) for both classes. `crazing` also reaches a 100% Recall (45/45), meaning not a single thermal cracking sample is missed, with a Precision of 95.7% due to two `pitted_surface` images being predicted as `crazing`.

The class with the lowest F1-Score is `inclusion` (93.6%), which still achieves an excellent 97.8% Recall (44/45 detected) and `89.8%` Precision. Figure 3 displays the $6 \times 6$ Confusion Matrix on the Test set, showing the exact breakdown of the 8 misclassified images:

![CNN Test Set Confusion Matrix](img/cnn_confusion_matrix.png)

As shown in Figure 3, only 1 true `inclusion` is misclassified (predicted as `pitted_surface`), while 4 `pitted_surface` samples (2 predicted as `crazing` and 2 as `inclusion`) and 3 `scratches` samples (predicted as `inclusion`) account for the remaining errors. This happens because thin vertical scratches and elongated pit clusters share a very similar dark, narrow geometry with non-metallic inclusions at a $64 \times 64$ resolution.

## 4. Explainable AI (XAI): Grad-CAM Spatial Localization Audit

Although our 2D CNN achieves over 97% accuracy on the Test set, as stated in our initial objectives, classification alone is not enough in an industrial environment. Plant engineers need to see where the defect is located on the steel sheet and confirm that the network is making its decisions for the right physical reasons. This is where Grad-CAM (*Gradient-weighted Class Activation Mapping*) comes in.

To objectively verify whether the CNN focuses on the actual physical defects, we use the ground-truth annotations included in the dataset. The `ANNOTATIONS/` folder contains 1,800 `.xml` files (one per image) in Pascal VOC format, where human metallurgical inspectors drew rectangular bounding boxes using the pixel coordinates `xmin`, `ymin`, `xmax`, and `ymax` around every real defect.

Crucially, because our CNN never saw these bounding boxes during training (it only learned from image-level class labels), the `.xml` annotations act as an independent blind exam to audit where the neural network is actually looking. All the code for this explainability audit is implemented in this [Jupyter Notebook](notebooks/gradcam_explainability.ipynb).

### 4.1. How Grad-CAM Works on Our 2D CNN
Using our trained `SteelDefectCNN` architecture and its saved weights, we intercept the forward pass inside the third (final) convolutional block, right after the `ReLU` activation on the 64 feature maps of size $16 \times 16$, just before the last `MaxPool2d` layer. At this exact stage, the network captures high-level visual patterns while still preserving the 2D spatial geometry of the steel sheet.

We then let the image finish passing through the rest of the network, take the output score of the predicted defect class, and call `.backward()` to compute the gradients of that score with respect to the 64 feature maps. By averaging each map's gradients, we obtain an importance weight for every filter. Finally, we compute the weighted sum of all 64 maps, apply `ReLU` (keeping only regions that contribute positive evidence to the prediction), and resize the resulting heatmap to $200 \times 200$ pixels so it can be overlaid directly on the original steel capture.

### 4.2. Spatial Localization Metrics
Once we generate the $200 \times 200$ Grad-CAM heatmap for each image, we evaluate its spatial alignment against the human inspector's `.xml` boxes using three quantitative metrics:
1. **Defect Area (%):** The percentage of the image area covered by the inspector's bounding boxes. This serves as our Random Baseline, is this, the exact probability of hitting the defect if we picked a pixel completely at random.
2. **Pointing Game Accuracy (%):** Measures whether the single hottest pixel in the Grad-CAM heatmap (the point of maximum attention) lands inside a ground-truth defect box.
3. **Energy Inside Box (%):** The percentage of the total Grad-CAM heatmap intensity concentrated inside the inspector's bounding boxes.

### 4.3. Application & Quantitative Audit Results
To run the audit, we load our trained `SteelDefectCNN` model and evaluate it on the 270 unseen Test images. We define two helper functions: the first parses each image's `.xml` file to extract the inspector's bounding-box coordinates, and the second computes the $200 \times 200$ Grad-CAM heatmap following the procedure described in Section 4.1.

For every Test image, we build a $200 \times 200$ binary ground-truth mask (`1` for pixels inside an inspector's box, `0` outside) and compare it against the Grad-CAM heatmap to calculate the three metrics above. Table 4 groups the results by defect class alongside the global average (`OVERALL`), while Figure 4 compares the Random Baseline (`Defect Area %`) against the Grad-CAM Pointing Game Accuracy across all six defect families:

**Table 4. Quantitative Grad-CAM spatial localization metrics across the 270 unseen Test images.**
| class_name      |   Defect_Area (%) |   Pointing_Game (%) |   Energy_In_Box (%) |
|:----------------|------------------:|--------------------:|--------------------:|
| crazing         |             48.65 |               80.00 |               53.71 |
| inclusion       |             21.81 |               13.33 |               21.18 |
| patches         |             35.04 |               91.11 |               53.58 |
| pitted_surface  |             79.82 |               77.78 |               84.53 |
| rolled-in_scale |             30.88 |               57.78 |               31.73 |
| scratches       |             19.45 |               80.00 |               40.57 |
| OVERALL         |             39.28 |               66.67 |               47.55 |

![Grad-CAM Pointing Game Accuracy vs. Random Baseline](img/gradcam_pointing_game_vs_baseline.png)

Overall, Grad-CAM achieves 66.67% in the Pointing Game compared to the 39.28% random baseline (+27.4 percentage points above chance) and concentrates 47.55% of its total attention energy inside the ground-truth boxes. It is worth emphasizing that the CNN learned to locate these defects on its own without ever seeing a single bounding box during training.

Among individual classes, `scratches` stands out as the most impressive localization result. Even though mechanical scratches occupy less than 20% of the image, Grad-CAM places its peak attention inside the inspector's box 80.00% of the time and concentrates 40.57% of its total heatmap energy inside that narrow strip.

`patches`, `crazing`, and `rolled-in_scale` also achieve strong spatial localization, confirming that the CNN actively looks at oxidation spots, micro-cracks, and crushed oxide scales. In addition, because `pitted_surface` covers almost the entire steel sheet, its Pointing Game accuracy naturally stays close to the random baseline, while 84.53% of its total heatmap energy falls inside the defect regions.

However, `inclusion` reveals the most valuable insight of the entire audit. Despite achieving a 97.8% Recall in Section 3, `inclusion` scores only 13.33% in the Pointing Game. In other words, the CNN classifies `inclusion` accurately, but for the wrong spatial reason. Looking back at the optical physics audit in Table 1, `inclusion` has the lowest optical contrast and the lowest edge energy of all six classes. Instead of focusing on the faint dark slag mark itself, the CNN learned a background shortcut: it identifies `inclusion` by looking at the large, smooth, featureless steel background surrounding the defect. Without Grad-CAM, an engineer looking only at classification accuracy would never have caught this hidden shortcut. In a production steel mill, solving this would require higher input resolution or a dedicated object-detection architecture trained directly with the `.xml` bounding boxes.

#### 4.3.1. Visual Inspection: Human Inspector Boxes vs. Grad-CAM Heatmaps
To visually confirm these findings, Figure 5 compares an unseen Test capture from each defect class against its Grad-CAM heatmap overlaid with the inspector's white dashed `.xml` boxes and a white star marking the Pointing Game peak:

![Grad-CAM Explainability: Human Inspection vs. CNN Heatmaps](img/gradcam_heatmaps.png)

Figure 5 visually confirms every quantitative pattern seen in Table 4. In `scratches`, the bright red Grad-CAM band traces the horizontal scratch pixel-for-pixel inside the white dashed box. Similarly, in `patches`, `crazing`, and `rolled-in_scale`, the hottest red regions and white peak stars land directly on top of the oxidation spots, cracks, and oxide scales. In contrast, for `inclusion`, a massive red region illuminates almost the entire smooth gray background to the right of the vertical dashed box rather than isolating the dark inclusion inside it, providing clear visual proof of the background shortcut uncovered by our XAI audit.

## 5. Real-Time Edge Computing Benchmark (CPU Viability)
Building models that classify accurately or generate heatmaps to locate defects is not worth much if they take too long to run or require an expensive GPU. In this section, we evaluate how much time our model needs to process images in real time.

Our trained CNN contains 548,710 parameters and takes up only 2.10 MB on disk, which is almost nothing for a modern computer and allows us to run it on a standard PC with a regular CPU, without buying a GPU.

To verify this, we run an edge computing benchmark, that is, we measure how much time our model needs on a standard CPU across 3 real factory scenarios:

1. **Continuous inspection:** the camera captures an image and the CNN classifies it instantly, without computing Grad-CAM.
2. **Explainable diagnostic:** when a steel defect alarm is triggered, the model both classifies the defect and computes the Grad-CAM heatmap.
3. **Multiple cameras in parallel:** in a rolling mill, several cameras operate in parallel to cover the full width of the steel strip. In this scenario, we assume 16 cameras are needed across the strip width, so we process 16 images at the same time to take full advantage of the CPU.

### 5.1. Benchmark Methodology & Industrial Speed Conversion
The full benchmark code is implemented in this [Jupyter Notebook](notebooks/edge_inference_benchmark.ipynb). First, we load the model and data following the same setup as in [Grad-CAM Explainability](notebooks/gradcam_explainability.ipynb): we load the test images, normalize them using the training mean and standard deviation, and reuse the same trained CNN and Grad-CAM function.

Next, we measure how long each image takes to process. First, we run 20 images as a warm-up without timing them so the CPU and `PyTorch` can initialize properly. Afterwards, we time each of the three operating modes above. For the first two modes, we take 200 measurements, while for the third mode (where 16 images enter the model together), we run 100 batches and divide each batch time by 16 to obtain the latency in milliseconds per image.

We measure 3 key metrics:
* **Mean and 95th Percentile (P95) Latency:** how many milliseconds an image takes on average, and how long it takes in the typical worst case. Even a single slow spike can cause a frame to be dropped.
* **Frames per Second (FPS):** how many images each mode can process per second.
* **Maximum Strip Speed:** each $200 \times 200$ pixel capture covers roughly 10 cm ($0.10\text{ m}$) of the steel strip, so the maximum inspectable strip speed is calculated as FPS multiplied by $0.10\text{ m/frame}$.

### 5.2. Latency Results & Plant Deployment Architecture
Once all measurements are collected, Table 5 summarizes the differences across the three modes:

**Table 5. Standard CPU inference latency, throughput (FPS), and maximum inspectable steel strip velocity across operating modes.**
| Operating_Mode   |   Mean_Latency_ms |   P95_Latency_ms |   Throughput_FPS |   Max_Strip_Speed_m_s |
|:-----------------|------------------:|-----------------:|-----------------:|----------------------:|
| CNN Only         |              2.12 |             3.63 |            472.5 |                  47.3 |
| CNN + Grad-CAM   |             10.64 |            15.65 |             94   |                   9.4 |
| CNN Batch of 16  |              1.23 |             1.59 |            815.3 |                  81.5 |

The first mode takes only 2.12 ms per image, reaching 472.5 frames per second. This means the steel strip can move at up to 47.3 m/s, which is well above industrial speeds. Moreover, when we process 16 images at the same time, performance nearly doubles: the model classifies over 815 images per second, supporting strip speeds of up to 81.5 m/s.

However, when we also compute Grad-CAM frame by frame, throughput drops significantly. The model can only classify and generate Grad-CAM heatmaps for 94 images per second, limiting the maximum strip speed to 9.4 m/s, less than half of our 20 m/s industrial reference.

These results can be seen visually in Figure 6:

![Edge Computing Benchmark on Standard CPU](img/edge_latency_benchmark.png)

### 5.3. Batches of 16 Images with Grad-CAM
Looking at Table 5 and Figure 6, the single-image Grad-CAM speed is not yet fast enough on its own. In a real factory, inspection usually works in a hybrid way: first, all captures are classified, and only the defective ones are sent to Grad-CAM. When defects are rare, the model can easily keep up, but if a long sequence of consecutive captures contains defects, single-image Grad-CAM would eventually fall behind real time. Therefore, we test what happens when we pass batches of 16 images directly into Grad-CAM simultaneously. If this batched mode clears the 20 m/s threshold, we can guarantee real-time explainability even under worst-case conditions.

**Table 6. Standard CPU inference latency, throughput (FPS), and maximum inspectable steel strip velocity for CNN + Grad-CAM with batches of 16 images.**
| Operating_Mode             |   Mean_Latency_ms |   P95_Latency_ms |   Throughput_FPS |   Max_Strip_Speed_m_s |
|:---------------------------|------------------:|-----------------:|-----------------:|----------------------:|
| CNN + Grad-CAM Batch of 16 |              4.12 |             8.08 |            242.9 |                  24.3 |

As shown in Table 6, the results are much better than with single-image Grad-CAM (dropping latency from 10.64 ms down to 4.12 ms per image and reaching 24.3 m/s). Figure 7 compares all four operating modes side by side:

![Edge Computing Benchmark on Standard CPU with all models](img/edge_latency_benchmark_16.png)

Even in the extreme (though unlikely) scenario where every single captured image is defective, batched Grad-CAM still exceeds the 20 m/s rolling mill speed. In practice, by processing images in batches of 16, classifying every capture and running Grad-CAM on defective ones, our system easily surpasses the industrial speed requirement using only a standard CPU on a regular computer. 

## 6. Interactive Web Application for Plant Inspection
In this section, we use `Streamlit` to build a clean, interactive web application that allows plant engineers to upload any steel surface image and obtain both the defect classification and its Grad-CAM heatmap in real time. Users can also browse images from the unseen Test set to inspect how the model behaves on new data. The full application code is implemented in [`app/steel_inspection_app.py`](app/steel_inspection_app.py).

`Streamlit` is a Python library for creating interactive web applications with minimal code. It automatically builds the user interface directly from Python and can be run locally or deployed online on Streamlit Community Cloud.

The application is structured as follows:

In the left sidebar, the user can choose either to upload their own steel surface image or to pick one from the blind Test set, filtered by defect class. There is also a slider to adjust the opacity of the Grad-CAM heatmap so the user can smoothly compare the original capture and the attention overlay. Finally, a checkbox allows the user to show or hide the human inspector's `.xml` bounding boxes to verify whether Grad-CAM aligns with the ground-truth defect location.

In the main panel, right below the title and description, the application displays 4 live KPIs: the predicted defect class, the model's confidence percentage, the real CPU inference latency in milliseconds, and the inspector audit, which is indicating whether the classification matches the ground truth and whether the Grad-CAM peak star lands inside the inspector's bounding box.

Below the KPIs, the visual results are organized into two columns. On the left, two side-by-side images display the original $200 \times 200$ capture and the Grad-CAM heatmap overlaid with the peak star and optional `.xml` boxes. On the right, a horizontal bar chart shows the predicted probability for each of the six defect classes so the engineer can assess model confidence, followed by a compact table reporting the four optical physics descriptors for that exact capture.

In short, this interactive dashboard brings together every component built throughout the project, such as optical physics, 2D CNN classification, Grad-CAM explainability, and real-time CPU inference, into a practical tool that plant engineers can use directly on the shop floor.

To run the application locally from the `Proyecto3` directory (opening in your browser at `http://localhost:8501`) or in the following [link](https://realtimeedgecomputingbenchmark-ayknfvisgvmembtg9guzrz.streamlit.app/). The following animated walkthrough shows the application in action:

![Interactive Web Application for Steel Surface Defect Inspection](img/steel_inspection_app.gif)

## 7. Conclusions
Across this project, we have built a complete, end-to-end industrial computer vision pipeline for steel surface defect inspection that combines optical physics, deep learning, explainable AI, real-time edge benchmarking, and interactive deployment.

Starting from the raw $200 \times 200$ captures of the NEU Surface Defect Database, our optical physics audit revealed that each metallurgical defect carries a distinct physical signature in brightness, contrast, Sobel edge energy, and directional anisotropy. These four engineered descriptors alone enabled a baseline Random Forest model to achieve 95.19% accuracy on the blind Test set. However, training a lightweight 2D Convolutional Neural Network directly on the $64 \times 64$ image matrices pushed performance even further to 97.04% Test Accuracy and Macro F1-Score, achieving 100% F1-Score on both `patches` and `rolled-in_scale` while preserving the spatial geometry required for visual explainability.

Opening the neural network's "black box" with Grad-CAM and auditing it against 270 unseen `.xml` bounding-box annotations proved the real-world value of Explainable AI. Without ever seeing a single bounding box during training, the CNN achieved 66.67% Pointing Game Accuracy overall versus a 39.28% random baseline, reaching 80.00% on narrow mechanical `scratches` (more than 4x better than random) and 91.11% on `patches`. Just as importantly, Grad-CAM uncovered a hidden background shortcut on `inclusion` (13.33% Pointing Game despite 97.8% Recall), demonstrating why visual spatial auditing is essential before trusting high accuracy numbers in production.

Finally, our edge computing benchmark confirmed that this compact 2.10 MB model (548,710 parameters) is fully viable on a standard industrial CPU without an expensive GPU. Classification alone runs at 47.3 m/s per single frame and 81.5 m/s in batches of 16, while batching 16 captures through Grad-CAM simultaneously reaches 24.3 m/s, which is surpassing the 20 m/s hot-rolling mill requirement even under worst-case defect rates. Wrapping the entire workflow inside an interactive Streamlit web application closes the gap between deep learning research and practical quality control on the factory floor.
