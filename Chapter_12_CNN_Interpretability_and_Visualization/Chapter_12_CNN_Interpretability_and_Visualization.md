**Volume 20. Convolutional Neural Networks**


# 12. CNN Interpretability and Visualization

## 12.00 Why CNN Interpretability Matters

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Convolutional Neural Networks (CNNs) have achieved remarkable performance in image classification, object detection, semantic segmentation, and various computer vision applications. However, high predictive accuracy does not necessarily indicate that a model understands visual information in a meaningful or reliable manner. CNN interpretability addresses this limitation by investigating how neural networks process visual inputs, construct internal representations, and generate predictions.

Unlike traditional computer vision algorithms that rely on explicitly designed filters, mathematical transformations, and decision rules, CNNs automatically learn features from training data. Their internal representations emerge through the optimization of millions of interconnected parameters. Although this learning mechanism enables powerful feature extraction, it also makes the relationship between input information and final predictions difficult to understand.

The black-box nature of deep neural networks becomes particularly problematic when CNNs are deployed in environments where incorrect predictions can produce significant consequences. In medical imaging, autonomous driving, industrial inspection, and robotics, understanding why a model produces a particular prediction can be as important as the prediction itself. Interpretability provides mechanisms for investigating model behavior beyond conventional performance metrics.

A CNN processes visual information through hierarchical feature representations. Early convolutional layers typically respond to elementary visual patterns such as edges, color transitions, and local textures. Intermediate layers combine these patterns into more complex structures, while deeper layers may represent object parts and task-specific semantic information. Interpretability helps researchers examine how these representations emerge and interact.

Understanding the hierarchical organization of learned features is important for determining whether a CNN extracts information relevant to its intended task. For example, an industrial defect classification model should ideally respond to scratches, cracks, deformation, or abnormal surface textures rather than unrelated background patterns. Visualization techniques can help identify whether learned representations correspond to meaningful physical characteristics.

One of the most important motivations for CNN interpretability is the identification of shortcut learning. Shortcut learning occurs when a model exploits statistical correlations that simplify prediction without capturing the underlying characteristics of the target concept. A CNN may associate particular backgrounds, lighting conditions, camera artifacts, or image acquisition environments with specific classes, resulting in misleadingly high validation accuracy.

Consider an image classification system trained to distinguish defective products from normal products. If defective samples are consistently photographed against a different background, the CNN may learn to recognize background differences instead of actual defects. Such a model can perform well on a similarly constructed test dataset but fail when deployed in a production environment where background conditions are identical.

Interpretability also contributes to dataset quality assessment. When visualization repeatedly reveals that predictions depend on irrelevant image regions, researchers can investigate whether the training dataset contains systematic biases, inconsistent annotations, or insufficient environmental diversity. This feedback supports improvements in data collection, preprocessing, augmentation, and labeling strategies before additional model training is performed.

Filter and feature map visualization provides a fundamental approach to understanding internal CNN representations. Learned convolutional filters can reveal patterns encoded within network parameters, while feature maps demonstrate how individual channels respond to specific input images. Examining these responses across multiple layers helps identify redundant features, inactive channels, and transformations of spatial information throughout the network.

Saliency maps offer another important approach by estimating the sensitivity of model predictions to individual input pixels. Gradient-based saliency methods calculate how small changes in input values may influence a selected output score. These techniques provide localized information about potentially influential image regions, although high gradient magnitude should not automatically be interpreted as evidence of causal importance.

Gradient-weighted Class Activation Mapping, commonly known as Grad-CAM, combines gradient information with convolutional feature maps to produce class-specific localization results. By estimating the importance of feature channels for a selected prediction, Grad-CAM identifies spatial regions associated with the model\'s output. Grad-CAM++ extends this approach and can improve localization in certain cases involving multiple object instances.

Occlusion sensitivity examines model behavior through controlled modifications of input images. Selected image regions are systematically covered or replaced, and the resulting changes in prediction scores are measured. If removing a particular region substantially decreases a target class score, that region may contain important predictive information. However, artificial occlusion patterns can introduce distribution shifts that complicate interpretation.

CNN interpretability extends beyond individual predictions to the analysis of high-dimensional feature embeddings. Learned embeddings encode visual information in numerical representation spaces where related samples may exhibit similar characteristics. Dimensionality reduction techniques such as t-distributed Stochastic Neighbor Embedding (t-SNE) and Uniform Manifold Approximation and Projection (UMAP) support exploratory analysis of these representations.

Embedding visualization can help identify overlapping classes, unusual samples, mislabeled images, and potentially underrepresented categories. Nevertheless, low-dimensional projections do not perfectly preserve the original geometry of high-dimensional feature spaces. Apparent clusters and distances should therefore be interpreted carefully and supported by quantitative measurements rather than treated as definitive evidence of representation quality.

Error case visualization is particularly valuable for connecting interpretability with practical model evaluation. Instead of examining only aggregate accuracy, precision, recall, or intersection over union, engineers can investigate individual failure cases. Comparing correct predictions, false positives, false negatives, and low-confidence outputs helps reveal recurring failure patterns that may remain hidden within conventional evaluation reports.

Interpretability is equally important in object detection and semantic segmentation. Detection models must identify both object categories and spatial locations, while segmentation models assign semantic information to individual pixels. Visualization methods adapted to these tasks can help investigate missed objects, inaccurate bounding boxes, incorrect segmentation boundaries, and confusion between neighboring object instances or visually similar categories.

In industrial computer vision, interpretability provides a connection between learned representations and physical manufacturing processes. Engineers can examine whether a CNN responds to genuine material defects, geometric abnormalities, assembly errors, or surface contamination. This information supports communication between AI developers, manufacturing specialists, and quality control personnel who possess domain-specific knowledge about acceptable product characteristics.

Within robotics and Physical AI systems, CNN interpretability becomes increasingly important because perception outputs influence subsequent planning and physical actions. Incorrect visual representations can propagate through object tracking, environmental understanding, navigation, and manipulation modules. Investigating perception failures helps engineers identify weaknesses before they contribute to unsafe movements or unreliable autonomous behavior.

Interpretability also supports transfer learning and domain adaptation. A pretrained CNN may contain representations that are effective for natural images but less suitable for specialized industrial, medical, thermal, or robotic vision environments. Comparing internal activations before and after fine-tuning helps researchers investigate whether the network has adapted to relevant domain characteristics while retaining useful general visual features.

An important distinction must be maintained between interpretability, explainability, and reliability. Interpretability concerns the understanding of model mechanisms and representations, while explainability often focuses on communicating the factors associated with particular predictions. Reliability concerns consistent and dependable performance under specified conditions. These properties are related, but an interpretable prediction does not necessarily guarantee a correct or reliable outcome.

Visualization methods themselves must also be evaluated carefully. Visually convincing heatmaps can produce misleading impressions of model understanding, especially when explanation techniques are sensitive to preprocessing, target layer selection, or visualization parameters. Sanity checks involving parameter randomization, input perturbation, and comparisons between independent explanation methods can help assess whether explanations genuinely reflect learned model behavior.

From an engineering perspective, interpretability should be integrated throughout the CNN development lifecycle rather than applied only after deployment. During dataset preparation, it can reveal potential biases. During training, it can support feature analysis and debugging. During evaluation, it can expose systematic failure patterns. During deployment, it can assist in investigating unexpected predictions and changes in operational environments.

Ultimately, CNN interpretability transforms convolutional neural networks from systems evaluated primarily through numerical performance into systems whose internal behavior can be systematically investigated. Filter visualization, saliency maps, Grad-CAM, Grad-CAM++, occlusion sensitivity, embedding visualization, and error case analysis provide complementary perspectives for understanding learned visual representations and prediction mechanisms.

The objective of CNN interpretability is not to eliminate every uncertainty associated with deep learning but to establish a more transparent, measurable, and evidence-based understanding of model behavior. When combined with rigorous evaluation, domain expertise, robustness testing, and operational monitoring, interpretability becomes an essential foundation for developing dependable computer vision systems and trustworthy Physical AI applications.

합성곱 신경망(Convolutional Neural Networks, CNNs)은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation) 및 다양한 컴퓨터 비전(Computer Vision) 응용 분야에서 뛰어난 성능을 달성해 왔다. 그러나 높은 예측 정확도(Predictive Accuracy)가 반드시 모델이 시각 정보를 의미 있고 신뢰할 수 있는 방식으로 이해한다는 것을 의미하지는 않는다. CNN 해석 가능성(CNN Interpretability)은 신경망이 시각적 입력을 어떻게 처리하고, 내부 표현(Internal Representations)을 구성하며, 예측을 생성하는지 조사함으로써 이러한 한계를 해결한다.

명시적으로 설계된 필터(Explicitly Designed Filters), 수학적 변환(Mathematical Transformations), 의사결정 규칙(Decision Rules)에 의존하는 전통적인 컴퓨터 비전 알고리즘과 달리, CNN은 학습 데이터로부터 특징(Features)을 자동으로 학습한다. 내부 표현은 수백만 개의 상호 연결된 매개변수(Parameters)를 최적화하는 과정에서 형성된다. 이러한 학습 메커니즘은 강력한 특징 추출(Feature Extraction)을 가능하게 하지만, 입력 정보와 최종 예측 사이의 관계를 이해하기 어렵게 만들기도 한다.

딥러닝 신경망(Deep Neural Networks)의 블랙박스 특성(Black-Box Nature)은 잘못된 예측이 중대한 결과를 초래할 수 있는 환경에 CNN이 배포될 때 특히 문제가 된다. 의료 영상(Medical Imaging), 자율주행(Autonomous Driving), 산업 검사(Industrial Inspection), 로보틱스(Robotics) 분야에서는 모델이 특정 예측을 생성한 이유를 이해하는 것이 예측 자체만큼 중요할 수 있다. 해석 가능성은 기존 성능 지표(Performance Metrics)를 넘어 모델의 동작을 조사할 수 있는 메커니즘을 제공한다.

CNN은 계층적 특징 표현(Hierarchical Feature Representations)을 통해 시각 정보를 처리한다. 초기 합성곱 계층(Early Convolutional Layers)은 일반적으로 에지(Edges), 색상 전이(Color Transitions), 국소 텍스처(Local Textures)와 같은 기본적인 시각 패턴에 반응한다. 중간 계층(Intermediate Layers)은 이러한 패턴을 결합하여 더 복잡한 구조를 형성하며, 심층 계층(Deeper Layers)은 객체의 부분이나 특정 작업에 특화된 의미론적 정보(Task-Specific Semantic Information)를 표현할 수 있다. 해석 가능성은 이러한 표현이 어떻게 형성되고 발전하는지 연구하는 데 도움을 준다.

학습된 특징의 계층적 구성을 이해하는 것은 CNN이 의도한 작업과 관련된 정보를 추출하는지 판단하는 데 중요하다. 예를 들어, 산업 결함 분류 모델(Industrial Defect Classification Model)은 관련 없는 배경 패턴이 아니라 긁힘(Scratches), 균열(Cracks), 변형(Deformation), 비정상적인 표면 텍스처(Abnormal Surface Textures)에 반응하는 것이 바람직하다. 시각화 기법(Visualization Techniques)은 학습된 표현이 의미 있는 물리적 특성과 대응하는지 확인하는 데 도움을 줄 수 있다.

CNN 해석 가능성의 가장 중요한 목적 중 하나는 지름길 학습(Shortcut Learning)을 식별하는 것이다. 지름길 학습은 모델이 대상 개념의 근본적인 특성을 학습하지 않고 예측을 단순화하는 통계적 상관관계(Statistical Correlations)를 활용하는 현상을 의미한다. CNN은 특정 배경, 조명 조건, 카메라 아티팩트(Camera Artifacts), 이미지 획득 환경을 특정 클래스와 연결하여 학습할 수 있다. 그 결과 오해를 유발할 정도로 높은 검증 정확도(Validation Accuracy)를 달성할 수 있다.

결함 제품과 정상 제품을 구분하도록 학습된 이미지 분류 시스템을 생각해 보자. 결함 샘플이 항상 정상 샘플과 다른 배경에서 촬영된다면, CNN은 실제 결함 대신 배경의 차이를 인식하도록 학습할 수 있다. 이러한 모델은 유사한 방식으로 구성된 테스트 데이터셋(Test Dataset)에서는 우수한 성능을 보일 수 있지만, 실제 생산 환경에서 배경 조건이 동일해지면 제대로 작동하지 않을 수 있다.

해석 가능성은 데이터셋 품질 평가(Dataset Quality Assessment)에도 기여한다. 시각화를 통해 모델의 예측이 반복적으로 관련 없는 이미지 영역에 의존한다는 사실이 드러나면, 연구자는 학습 데이터셋에 체계적인 편향(Systematic Biases), 일관성이 부족한 어노테이션(Inconsistent Annotations), 불충분한 환경적 다양성이 존재하는지 조사할 수 있다. 이러한 피드백은 추가적인 모델 학습을 수행하기 전에 데이터 수집(Data Collection), 전처리(Preprocessing), 데이터 증강(Data Augmentation), 라벨링(Labeling) 전략을 개선하는 데 활용된다.

필터 및 특징 맵 시각화(Filter and Feature Map Visualization)는 CNN 내부 표현을 이해하기 위한 기본적인 접근 방식이다. 학습된 합성곱 필터(Convolutional Filters)는 네트워크 매개변수에 인코딩된 패턴을 보여줄 수 있으며, 특징 맵(Feature Maps)은 개별 채널이 특정 입력 이미지에 어떻게 반응하는지 나타낸다. 여러 계층에 걸쳐 이러한 반응을 조사하면 중복 특징(Redundant Features), 비활성 채널(Inactive Channels), 네트워크 내부에서 공간 정보(Spatial Information)가 변환되는 과정을 파악할 수 있다.

살리언시 맵(Saliency Maps)은 개별 입력 픽셀에 대한 모델 예측의 민감도(Sensitivity)를 추정하는 또 다른 중요한 접근 방식이다. 기울기 기반 살리언시 방법(Gradient-Based Saliency Methods)은 입력값의 작은 변화가 선택된 출력 점수(Output Score)에 어떤 영향을 미칠 수 있는지 계산한다. 이러한 기법은 잠재적으로 중요한 이미지 영역에 대한 국소화된 정보를 제공하지만, 높은 기울기 크기(Gradient Magnitude)를 인과적 중요성(Causal Importance)의 증거로 자동 해석해서는 안 된다.

일반적으로 Grad-CAM(Gradient-weighted Class Activation Mapping)이라고 불리는 기울기 가중 클래스 활성화 매핑(Gradient-Weighted Class Activation Mapping)은 기울기 정보와 합성곱 특징 맵을 결합하여 클래스별 위치 정보를 생성한다. 선택된 예측에 대한 특징 채널(Feature Channels)의 중요도를 추정함으로써 Grad-CAM은 모델의 출력과 관련된 공간 영역을 식별한다. Grad-CAM++는 이러한 접근 방식을 확장한 방법으로, 여러 객체 인스턴스가 포함된 특정 상황에서 위치 추정 성능을 개선할 수 있다.

가림 민감도(Occlusion Sensitivity)는 입력 이미지에 대한 통제된 수정을 통해 모델의 동작을 조사한다. 선택된 이미지 영역을 체계적으로 가리거나 다른 값으로 대체한 다음, 그에 따른 예측 점수의 변화를 측정한다. 특정 영역을 제거했을 때 대상 클래스 점수가 크게 감소한다면, 해당 영역에 중요한 예측 정보가 포함되어 있을 가능성이 있다. 그러나 인위적인 가림 패턴은 데이터 분포 변화(Distribution Shift)를 유발하여 해석을 복잡하게 만들 수 있다.

CNN 해석 가능성은 고차원 특징 임베딩(High-Dimensional Feature Embeddings)의 분석으로도 확장된다. 학습된 임베딩은 시각 정보를 수치적 표현 공간(Numerical Representation Spaces)에 인코딩하며, 서로 관련된 샘플은 유사한 특성을 나타낼 수 있다. t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)과 같은 차원 축소(Dimensionality Reduction) 기법은 이러한 표현을 탐색적으로 분석할 수 있도록 지원한다.

임베딩 시각화(Embedding Visualization)는 클래스 간 중첩(Class Overlap), 비정상 샘플(Unusual Samples), 잘못 라벨링된 이미지(Mislabeled Images), 잠재적으로 충분히 표현되지 않은 범주(Underrepresented Categories)를 식별하는 데 도움을 줄 수 있다. 그러나 저차원 투영(Low-Dimensional Projections)은 고차원 특징 공간의 원래 기하학적 구조(Geometry)를 완벽하게 보존하지 않는다. 따라서 시각적으로 나타나는 군집(Clusters)과 거리(Distances)는 신중하게 해석해야 하며, 표현 품질에 대한 확정적인 증거로 간주하기보다는 정량적 측정(Quantitative Measurements)을 통해 뒷받침해야 한다.

오류 사례 시각화(Error Case Visualization)는 해석 가능성을 실제 모델 평가와 연결하는 데 특히 유용하다. 엔지니어는 전체 정확도(Aggregate Accuracy), 정밀도(Precision), 재현율(Recall), 교집합 대비 합집합(Intersection over Union, IoU)과 같은 종합 지표만 조사하는 대신 개별 실패 사례를 분석할 수 있다. 올바른 예측(Correct Predictions), 거짓 양성(False Positives), 거짓 음성(False Negatives), 낮은 신뢰도 출력(Low-Confidence Outputs)을 비교하면 기존 평가 보고서에 드러나지 않는 반복적인 실패 패턴을 발견할 수 있다.

해석 가능성은 객체 탐지(Object Detection)와 의미론적 분할(Semantic Segmentation)에서도 중요하다. 객체 탐지 모델은 객체의 범주와 공간적 위치를 모두 식별해야 하며, 분할 모델은 개별 픽셀에 의미론적 정보를 할당한다. 이러한 작업에 맞게 조정된 시각화 방법은 탐지 누락(Missed Objects), 부정확한 경계 상자(Inaccurate Bounding Boxes), 잘못된 분할 경계(Incorrect Segmentation Boundaries), 서로 인접하거나 시각적으로 유사한 범주 및 객체 인스턴스 간의 혼동을 조사하는 데 도움을 줄 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 해석 가능성은 학습된 표현과 물리적인 제조 공정(Manufacturing Processes)을 연결하는 역할을 한다. 엔지니어는 CNN이 실제 재료 결함(Material Defects), 기하학적 이상(Geometric Abnormalities), 조립 오류(Assembly Errors), 표면 오염(Surface Contamination)에 반응하는지 조사할 수 있다. 이러한 정보는 AI 개발자, 제조 전문가, 품질 관리 담당자(Quality Control Personnel) 사이의 기술적 의사소통을 지원하며, 각 담당자가 보유한 도메인 전문 지식(Domain-Specific Knowledge)을 활용할 수 있도록 한다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 CNN 해석 가능성은 인식 결과가 이후의 계획 수립(Planning)과 물리적 동작(Physical Actions)에 영향을 미치기 때문에 더욱 중요해진다. 잘못된 시각적 표현은 객체 추적(Object Tracking), 환경 이해(Environmental Understanding), 내비게이션(Navigation), 조작(Manipulation) 모듈을 통해 연쇄적으로 전파될 수 있다. 인식 실패(Perception Failures)를 조사하면 엔지니어가 안전하지 않은 움직임이나 신뢰할 수 없는 자율 동작으로 이어지기 전에 문제를 식별할 수 있다.

해석 가능성은 전이 학습(Transfer Learning)과 도메인 적응(Domain Adaptation)도 지원한다. 사전 학습된 CNN(Pretrained CNN)은 자연 이미지(Natural Images)에 효과적인 표현을 보유하고 있을 수 있지만, 특수한 산업, 의료, 열화상(Thermal), 로보틱스 비전 환경에는 적합하지 않을 수 있다. 미세 조정(Fine-Tuning) 전후의 내부 활성화(Internal Activations)를 비교하면 연구자는 네트워크가 유용한 일반 시각 특징(General Visual Features)을 유지하면서 관련 도메인의 특성에 적응했는지 조사할 수 있다.

해석 가능성(Interpretability), 설명 가능성(Explainability), 신뢰성(Reliability) 사이에는 중요한 차이가 존재한다. 해석 가능성은 모델의 메커니즘과 표현을 이해하는 데 초점을 맞추며, 설명 가능성은 특정 예측과 관련된 요인을 전달하는 데 중점을 둔다. 신뢰성은 지정된 조건에서 일관되고 안정적으로 작동하는 성능과 관련된다. 이 세 가지 특성은 서로 연관되어 있지만, 해석 가능한 예측이 반드시 정확하거나 신뢰할 수 있는 결과를 보장하지는 않는다.

시각화 방법 자체도 신중하게 평가해야 한다. 시각적으로 설득력 있는 히트맵(Heatmaps)은 모델의 이해 능력에 대해 오해를 유발할 수 있으며, 특히 설명 기법이 전처리(Preprocessing), 대상 계층(Target Layer) 선택, 시각화 매개변수(Visualization Parameters)에 민감하게 반응하는 경우 더욱 그렇다. 매개변수 무작위화(Parameter Randomization), 입력 섭동(Input Perturbation), 서로 독립적인 설명 방법 간의 비교와 같은 건전성 검사(Sanity Checks)는 설명이 실제로 학습된 모델의 동작을 반영하는지 평가하는 데 도움을 줄 수 있다.

엔지니어링 관점에서 해석 가능성은 배포 이후에만 적용하는 것이 아니라 CNN 개발 생명주기(CNN Development Lifecycle) 전반에 통합되어야 한다. 데이터셋 준비 단계에서는 잠재적인 편향을 발견할 수 있다. 학습 단계에서는 특징 분석과 디버깅(Debugging)을 지원할 수 있다. 평가 단계에서는 체계적인 실패 패턴을 드러낼 수 있다. 배포 단계에서는 예상하지 못한 예측이나 운영 환경의 변화(Operational Environment Changes)를 조사하는 데 활용할 수 있다.

궁극적으로 CNN 해석 가능성은 합성곱 신경망을 주로 수치적 성능으로 평가하는 시스템에서 벗어나, 내부 동작을 체계적으로 조사할 수 있는 시스템으로 발전시킨다. 필터 시각화(Filter Visualization), 살리언시 맵(Saliency Maps), Grad-CAM, Grad-CAM++, 가림 민감도(Occlusion Sensitivity), 임베딩 시각화(Embedding Visualization), 오류 사례 분석(Error Case Analysis)은 학습된 시각적 표현과 예측 메커니즘을 이해하기 위한 상호 보완적인 관점을 제공한다.

CNN 해석 가능성의 목적은 딥러닝과 관련된 모든 불확실성을 제거하는 것이 아니라, 모델의 동작을 보다 투명하고 측정 가능하며 증거에 기반한 방식으로 이해할 수 있는 기반을 마련하는 것이다. 엄격한 평가(Rigorous Evaluation), 도메인 전문성(Domain Expertise), 강건성 테스트(Robustness Testing), 운영 모니터링(Operational Monitoring)과 결합될 때 해석 가능성은 신뢰할 수 있는 컴퓨터 비전 시스템과 믿을 수 있는 물리적 AI(Physical AI) 응용 시스템을 개발하기 위한 핵심적인 기반이 된다.

## 12.01 Filter and Feature Map Visualization [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Filter and feature map visualization is one of the fundamental techniques for understanding how convolutional neural networks (CNNs) process visual information. Although CNNs automatically learn filters during training, the resulting parameters are not always easy to interpret directly. Visualizing convolutional filters and their corresponding feature maps provides a practical way to investigate what patterns a network detects and how visual information is transformed across different layers.

A convolutional filter is a collection of learnable weights applied to a local region of an input tensor. During training, these weights are optimized through backpropagation to detect patterns that contribute to the network\'s objective. In early layers, filters often respond to simple structures such as horizontal edges, vertical edges, diagonal boundaries, color transitions, and basic textures. These patterns provide the building blocks for more complex visual representations.

Visualizing learned filters allows researchers to examine the spatial structures encoded in convolutional weights. For a standard two-dimensional convolution, each filter contains weights distributed across its kernel height, kernel width, and input channels. When a filter operates on an RGB image, its parameters span the red, green, and blue channels. Displaying these weights as normalized images can reveal whether a filter emphasizes particular orientations, color combinations, or spatial frequency patterns.

However, directly displaying convolutional weights requires careful interpretation. Weight values may contain both positive and negative components, and their absolute magnitudes do not necessarily correspond directly to the importance of a visual pattern. Normalization is commonly applied to map values into a visible intensity range. Researchers should preserve the distinction between positive and negative responses when analyzing filter structures because these components contribute differently to convolution outputs.

The appearance of learned filters also depends on network architecture, initialization, training data, optimization settings, and the stage of training. Filters from an untrained network may contain random patterns without meaningful task-specific organization. After training, some filters develop recognizable structures, while others may remain difficult to interpret visually. This variation does not automatically indicate that a filter is ineffective, because its contribution may depend on combinations with other filters and subsequent nonlinear operations.

Feature maps represent the outputs generated when convolutional filters are applied to input data. Each convolutional filter typically produces one output channel, and the resulting collection of channels forms a feature map tensor. These activations indicate how strongly different spatial locations respond to particular learned patterns. Unlike filter visualization, which examines the learned parameters, feature map visualization examines the actual responses produced by a network for a specific input image.

For an input image with dimensions \\\\(H \\times W \\times C\\\\), a convolutional layer transforms the input into an output tensor with dimensions \\\\(H\' \\times W\' \\times C\'\\\\). The output height and width depend on kernel size, stride, padding, and dilation, while the output channel count corresponds to the number of convolutional filters. Each output channel therefore provides a different representation of the original image, emphasizing patterns detected by its associated filter.

Feature map visualization commonly represents activation values as grayscale images or color-coded intensity maps. Bright regions may indicate strong positive activations, while dark regions may indicate weak or negative responses, depending on the activation function and visualization convention. When ReLU (Rectified Linear Unit) follows a convolution, negative values are suppressed to zero, making the resulting feature maps easier to interpret in terms of active spatial responses.

Examining feature maps from early convolutional layers provides insight into how CNNs identify basic visual structures. Some channels may respond strongly to horizontal boundaries, while others emphasize vertical edges, diagonal transitions, or local texture variations. In color-sensitive networks, certain channels may also respond to particular color distributions. These activations demonstrate how a network converts raw pixel information into intermediate representations that are more suitable for subsequent processing.

Intermediate convolutional layers generally contain more complex representations than early layers. Their feature maps may respond to combinations of edges, textures, repeated patterns, object boundaries, and local geometric structures. For example, a network trained to recognize industrial components may develop channels that respond to circular contours, surface irregularities, mechanical edges, or repeated structural patterns. Such responses reflect the gradual combination of lower-level visual information.

Deeper convolutional layers typically represent increasingly abstract and task-dependent information. Their activations may correspond to object parts, semantic structures, or combinations of visual characteristics associated with particular categories. Because spatial resolution often decreases as information passes through deeper layers, these feature maps may contain less precise localization information while representing more complex visual patterns. Their interpretation therefore requires consideration of both semantic abstraction and spatial information loss.

The relationship between filter visualization and feature map visualization is important for understanding CNN behavior. Filter visualization examines what a convolutional layer has learned in its parameters, whereas feature map visualization shows how those parameters respond to a particular input. A filter may appear to contain an edge-like structure, but its actual activation depends on the input image, preceding transformations, channel combinations, and surrounding network operations. Both perspectives are necessary for a more complete analysis.

A practical visualization workflow usually begins by selecting a trained CNN and an input image that represents the task being investigated. The model is placed in evaluation mode to prevent training-specific behavior, such as dropout, from affecting the observations. The input image must undergo the same preprocessing operations used during model inference, including resizing, normalization, and channel ordering. This consistency ensures that the visualized activations correspond to the model\'s actual processing conditions.

In PyTorch, intermediate activations can be collected using forward hooks attached to selected convolutional layers. A forward hook captures the output tensor generated during a forward pass without requiring modifications to the original model architecture. The collected tensors can then be detached from the computational graph and transferred to CPU memory for analysis. In TensorFlow and Keras, intermediate outputs can be obtained by constructing a secondary model that returns the outputs of selected internal layers.

After collecting feature maps, individual channels can be extracted and displayed independently. If a layer produces an activation tensor with dimensions \\\\(N \\times C \\times H \\times W\\\\), the visualization process selects one sample from the batch and examines its \\\\(C\\\\) channels. Each channel is then converted into a two-dimensional representation. This makes it possible to compare different learned responses within the same layer and investigate how their spatial activation patterns differ.

Channel selection is an important consideration because modern CNN architectures may contain hundreds or thousands of channels in a single layer. Displaying every feature map can create excessive visual complexity without providing meaningful additional information. Researchers often select representative channels, highly activated channels, or channels identified through quantitative activation statistics. This approach makes visualization more manageable while preserving the ability to investigate important network responses.

Activation statistics provide useful complementary information to visual inspection. The mean activation measures the average response across spatial locations, while the maximum activation indicates the strongest response within a feature map. The proportion of zero activations can help identify sparse or inactive channels, particularly in networks using ReLU. Comparing these statistics across different layers can reveal changes in activation distributions and provide clues about feature utilization.

Feature map visualization can also help identify dead or underutilized filters. A channel that consistently produces nearly zero activations across a diverse set of inputs may contribute little to the current model behavior. However, a low activation on a single image does not establish that a filter is inactive. Its importance must be evaluated across representative datasets, relevant classes, and different operating conditions before considering architectural modifications or pruning.

Comparing feature maps across different input images provides another useful perspective. When several images belong to the same class, researchers can investigate whether particular channels respond consistently to shared visual characteristics. When images belong to different classes, differences in activation patterns may reveal how the network separates visual categories. This analysis is particularly valuable for identifying whether the network learns class-relevant features or relies on unintended similarities in the dataset.

Feature map visualization is also useful for investigating the influence of image preprocessing and augmentation. Resizing, normalization, cropping, color transformations, and geometric augmentation can change the activation patterns produced by convolutional layers. By comparing the feature maps generated from original and transformed images, researchers can examine whether the network maintains meaningful responses under expected variations. This provides qualitative evidence about representation stability and sensitivity to input transformations.

Another important application involves examining feature maps under different environmental conditions. In industrial inspection, variations in illumination, camera exposure, surface reflectivity, and background appearance may influence convolutional activations. A model that depends excessively on lighting patterns rather than defect characteristics may produce noticeably different responses under changing acquisition conditions. Feature map comparisons can help identify these dependencies and guide improvements in dataset diversity and preprocessing strategies.

Filter and feature map visualization can also support comparisons between different CNN architectures. Researchers can examine how networks such as VGG, ResNet, DenseNet, MobileNet, and EfficientNet develop internal representations at different stages. Architectures with different convolutional structures, channel configurations, and computational strategies may produce different activation distributions. Such comparisons can help explain architectural behavior, although visual differences alone cannot establish that one architecture learns better representations than another.

In transfer learning, visualization provides a way to investigate how pretrained convolutional features change during fine-tuning. Early layers may preserve general visual characteristics learned from large-scale datasets, while deeper layers adapt more strongly to the target domain. Comparing feature maps before and after fine-tuning can reveal whether the model develops responses that better reflect specialized visual characteristics. This is particularly useful when adapting natural-image backbones to medical imaging, industrial inspection, or robotic perception.

Despite its usefulness, filter and feature map visualization has several limitations. A visually recognizable filter does not necessarily indicate that the network uses it effectively, and an apparently unstructured filter may still contribute to useful representations. Similarly, a strong feature map activation does not automatically mean that the corresponding region is responsible for a particular prediction. Activations must be interpreted in relation to the complete computational pathway and the model\'s final output.

Spatial resolution is another important limitation. Pooling, strided convolution, and other downsampling operations progressively reduce the spatial dimensions of feature maps. Consequently, deeper activations may represent broad regions rather than precise object boundaries. When feature maps are resized to match the original image dimensions, interpolation introduces additional visual effects. The resulting enlarged maps should therefore be understood as approximate spatial representations rather than exact localization measurements.

Visualization results can also be influenced by numerical precision, activation scaling, and display normalization. Applying independent normalization to every channel may make weak responses appear visually prominent, even when their original magnitudes are substantially different. Conversely, using a shared intensity scale may make some channels appear almost inactive. A reliable visualization workflow should document its normalization method and preserve the original activation statistics for quantitative comparison.

For practical CNN development, visualization should be combined with other interpretability techniques rather than treated as a complete explanation method. Filter and feature map analysis can be complemented by saliency maps, Grad-CAM, Grad-CAM++, and occlusion sensitivity. These methods provide different perspectives on input sensitivity, class-specific spatial relevance, and the influence of image regions on model predictions. Combining them can provide a more comprehensive understanding of how learned representations relate to classification or detection outcomes.

In robotics and Physical AI systems, filter and feature map visualization can support the investigation of perception models operating under real-world conditions. A camera-based perception network may encounter motion blur, partial occlusion, changing illumination, reflective surfaces, or unfamiliar objects. Examining internal activations under these conditions helps engineers investigate how visual representations respond to environmental changes and whether important perception features remain available to downstream tracking, planning, and control modules.

Ultimately, filter and feature map visualization provides an essential foundation for understanding the internal behavior of convolutional neural networks. By examining learned convolutional weights, layer-wise activations, channel responses, and hierarchical feature transformations, researchers can investigate how CNNs convert raw image information into increasingly complex representations. When combined with quantitative analysis, controlled experiments, and other interpretability methods, these techniques support more systematic debugging, architecture evaluation, and development of reliable computer vision systems.

필터 및 특징 맵 시각화(Filter and Feature Map Visualization)는 합성곱 신경망(Convolutional Neural Networks, CNNs)이 시각 정보를 어떻게 처리하는지 이해하기 위한 기본적인 기법 중 하나이다. CNN은 학습 과정에서 필터(Filter)를 자동으로 학습하지만, 이렇게 생성된 매개변수(Parameters)를 직접 해석하는 것은 항상 쉬운 일이 아니다. 합성곱 필터(Convolutional Filters)와 이에 대응하는 특징 맵(Feature Maps)을 시각화하면 네트워크가 어떤 패턴을 감지하고, 서로 다른 계층에서 시각 정보가 어떻게 변환되는지 실질적으로 조사할 수 있다.

합성곱 필터(Convolutional Filter)는 입력 텐서(Input Tensor)의 국소 영역(Local Region)에 적용되는 학습 가능한 가중치(Learnable Weights)의 집합이다. 학습 과정에서 이러한 가중치는 역전파(Backpropagation)를 통해 최적화되어 네트워크의 학습 목적에 기여하는 패턴을 감지한다. 초기 계층(Early Layers)의 필터는 일반적으로 수평 에지(Horizontal Edges), 수직 에지(Vertical Edges), 대각선 경계(Diagonal Boundaries), 색상 전이(Color Transitions), 기본 텍스처(Basic Textures)와 같은 단순한 구조에 반응한다. 이러한 패턴은 더욱 복잡한 시각적 표현을 구성하는 기본 요소가 된다.

학습된 필터를 시각화하면 연구자는 합성곱 가중치에 인코딩된 공간적 구조(Spatial Structures)를 조사할 수 있다. 표준 2차원 합성곱(Standard Two-Dimensional Convolution)의 각 필터는 커널의 높이(Kernel Height), 너비(Kernel Width), 입력 채널(Input Channels)에 걸쳐 분포된 가중치를 포함한다. 필터가 RGB 이미지에 적용되는 경우 해당 매개변수는 빨간색, 녹색, 파란색 채널(Red, Green, and Blue Channels)에 걸쳐 구성된다. 이러한 가중치를 정규화된 이미지(Normalized Images)로 표시하면 특정 방향, 색상 조합 또는 공간 주파수 패턴(Spatial Frequency Patterns)을 강조하는지 확인할 수 있다.

그러나 학습된 가중치를 직접 표시할 때는 신중한 해석이 필요하다. 가중치 값에는 양수와 음수 성분이 모두 포함될 수 있으며, 절대적인 크기가 시각적 패턴의 중요성과 반드시 직접적으로 일치하는 것은 아니다. 가시적인 강도 범위(Visible Intensity Range)로 값을 변환하기 위해 일반적으로 정규화(Normalization)가 적용된다. 필터 구조를 분석할 때는 양수와 음수의 반응이 서로 다르게 합성곱 출력에 기여하므로 두 성분 사이의 구분을 유지해야 한다.

학습된 필터의 형태는 네트워크 아키텍처(Network Architecture), 초기화(Initialization), 학습 데이터(Training Data), 최적화 설정(Optimization Settings), 학습 진행 단계에 따라서도 달라진다. 학습되지 않은 네트워크(Untrained Network)의 필터는 의미 있는 작업별 구조(Task-Specific Organization)가 없는 무작위 패턴을 포함할 수 있다. 학습 이후에는 일부 필터가 식별 가능한 구조를 형성하는 반면, 다른 필터는 시각적으로 해석하기 어려운 상태로 남을 수 있다. 이러한 차이가 반드시 필터의 비효율성을 의미하는 것은 아니다. 해당 필터의 기여도가 다른 필터와의 조합이나 후속 비선형 연산(Subsequent Nonlinear Operations)에 따라 결정될 수 있기 때문이다.

특징 맵(Feature Maps)은 합성곱 필터가 입력 데이터에 적용될 때 생성되는 출력값을 나타낸다. 일반적으로 각 합성곱 필터는 하나의 출력 채널(Output Channel)을 생성하며, 이렇게 만들어진 채널들의 집합이 특징 맵 텐서(Feature Map Tensor)를 구성한다. 이러한 활성화값(Activations)은 서로 다른 공간적 위치에서 특정 학습 패턴에 얼마나 강하게 반응하는지를 나타낸다. 학습된 매개변수를 조사하는 필터 시각화와 달리, 특징 맵 시각화는 특정 입력 이미지에 대해 네트워크가 실제로 생성하는 반응을 조사한다.

특징 맵 시각화는 일반적으로 활성화값을 회색조 이미지(Grayscale Images) 또는 색상으로 구분된 강도 맵(Color-Coded Intensity Maps)으로 표현한다. 시각화 방식과 활성화 함수(Activation Function)에 따라 밝은 영역은 강한 양의 활성화를 나타낼 수 있으며, 어두운 영역은 약하거나 음의 반응을 나타낼 수 있다. 합성곱 이후에 ReLU(Rectified Linear Unit)가 적용되면 음수 값은 0으로 억제된다. 따라서 생성된 특징 맵은 활성화된 공간적 반응(Active Spatial Responses)이라는 관점에서 더 쉽게 해석할 수 있다.

초기 합성곱 계층의 특징 맵을 조사하면 CNN이 기본적인 시각 구조를 어떻게 식별하는지 이해할 수 있다. 일부 채널은 수평 경계에 강하게 반응하고, 다른 채널은 수직 에지, 대각선 전이 또는 국소 텍스처 변화(Local Texture Variations)를 강조할 수 있다. 색상에 민감한 네트워크(Color-Sensitive Networks)에서는 특정 색상 분포에 반응하는 채널도 존재할 수 있다. 이러한 활성화는 네트워크가 원시 픽셀 정보(Raw Pixel Information)를 후속 처리에 더 적합한 중간 표현(Intermediate Representations)으로 변환하는 과정을 보여준다.

중간 합성곱 계층(Intermediate Convolutional Layers)은 일반적으로 초기 계층보다 더 복잡한 표현을 포함한다. 해당 특징 맵은 에지, 텍스처, 반복 패턴(Repeated Patterns), 객체 경계(Object Boundaries), 국소 기하학적 구조(Local Geometric Structures)의 조합에 반응할 수 있다. 예를 들어, 산업용 부품을 인식하도록 학습된 네트워크는 원형 윤곽(Circular Contours), 표면 불규칙성(Surface Irregularities), 기계적 에지(Mechanical Edges), 반복적인 구조 패턴(Repeated Structural Patterns)에 반응하는 채널을 형성할 수 있다. 이러한 반응은 저수준 시각 정보(Low-Level Visual Information)가 점진적으로 결합되는 과정을 반영한다.

심층 합성곱 계층(Deeper Convolutional Layers)은 일반적으로 점점 더 추상적이고 작업에 특화된 정보를 표현한다. 이러한 활성화는 객체의 부분(Object Parts), 의미론적 구조(Semantic Structures), 특정 범주와 연관된 시각적 특성의 조합에 대응할 수 있다. 정보가 심층 계층으로 전달되면서 공간 해상도(Spatial Resolution)가 감소하는 경우가 많기 때문에, 이러한 특징 맵은 더 복잡한 시각 패턴을 표현하는 대신 정확한 위치 정보가 줄어들 수 있다. 따라서 심층 특징 맵을 해석할 때는 의미론적 추상화(Semantic Abstraction)와 공간 정보 손실(Spatial Information Loss)을 함께 고려해야 한다.

필터 시각화와 특징 맵 시각화 사이의 관계는 CNN 동작을 이해하는 데 중요하다. 필터 시각화는 합성곱 계층이 매개변수에 무엇을 학습했는지 조사하는 반면, 특징 맵 시각화는 특정 입력에 대해 해당 매개변수가 어떻게 반응하는지 보여준다. 필터가 에지와 유사한 구조를 포함하는 것처럼 보이더라도 실제 활성화는 입력 이미지, 이전 단계의 변환, 채널 조합, 주변 네트워크 연산에 따라 달라진다. 따라서 보다 완전한 분석을 위해서는 두 가지 관점이 모두 필요하다.

실용적인 시각화 작업 흐름(Visualization Workflow)은 일반적으로 학습이 완료된 CNN과 조사 대상 작업을 대표하는 입력 이미지를 선택하는 것에서 시작한다. 모델은 드롭아웃(Dropout)과 같은 학습 단계의 동작이 관찰 결과에 영향을 미치지 않도록 평가 모드(Evaluation Mode)로 설정한다. 입력 이미지는 크기 조정(Resizing), 정규화(Normalization), 채널 순서(Channel Ordering) 등을 포함하여 실제 추론(Inference)에 사용되는 것과 동일한 전처리 과정을 거쳐야 한다. 이러한 일관성은 시각화된 활성화값이 모델의 실제 처리 조건을 반영하도록 보장한다.

PyTorch에서는 선택한 합성곱 계층에 순전파 훅(Forward Hooks)을 연결하여 중간 활성화값을 수집할 수 있다. 순전파 훅은 원래 모델 아키텍처를 수정하지 않고 순전파 과정에서 생성되는 출력 텐서를 가져온다. 수집된 텐서는 이후 계산 그래프(Computational Graph)에서 분리하고 CPU 메모리로 이동하여 분석할 수 있다. TensorFlow와 Keras에서는 선택한 내부 계층의 출력을 반환하는 보조 모델(Secondary Model)을 구성하여 중간 출력을 얻을 수 있다.

특징 맵을 수집한 후에는 개별 채널을 추출하여 독립적으로 표시할 수 있다. 계층이 \\\\(N \\times C \\times H \\times W\\\\) 형태의 활성화 텐서를 생성한다면, 시각화 과정에서는 배치(Batch)에서 하나의 샘플을 선택하고 해당 샘플의 \\\\(C\\\\)개 채널을 조사한다. 각 채널은 이후 2차원 표현으로 변환된다. 이를 통해 동일한 계층 내부에서 서로 다른 학습 반응을 비교하고 공간적 활성화 패턴의 차이를 조사할 수 있다.

채널 선택(Channel Selection)은 최신 CNN 아키텍처의 단일 계층이 수백 개 또는 수천 개의 채널을 포함할 수 있기 때문에 중요한 고려 사항이다. 모든 특징 맵을 표시하면 의미 있는 추가 정보를 제공하지 못하면서 시각적 복잡성만 과도하게 증가할 수 있다. 연구자는 일반적으로 대표 채널(Representative Channels), 높은 활성화 채널(Highly Activated Channels), 정량적인 활성화 통계(Quantitative Activation Statistics)를 통해 식별된 채널을 선택한다. 이러한 접근 방식은 중요한 네트워크 반응을 조사할 수 있는 능력을 유지하면서 시각화 결과를 관리하기 쉽게 만든다.

활성화 통계(Activation Statistics)는 시각적 검사(Visual Inspection)를 보완하는 유용한 정보를 제공한다. 평균 활성화(Mean Activation)는 공간적 위치 전체에 걸친 평균 반응을 측정하며, 최대 활성화(Maximum Activation)는 특징 맵에서 가장 강한 반응을 나타낸다. 0 활성화 비율(Proportion of Zero Activations)은 특히 ReLU를 사용하는 네트워크에서 희소하거나 비활성화된 채널을 식별하는 데 도움을 줄 수 있다. 서로 다른 계층의 이러한 통계를 비교하면 활성화 분포의 변화와 특징 활용 방식(Feature Utilization)에 대한 단서를 파악할 수 있다.

특징 맵 시각화는 비활성 필터(Dead Filters) 또는 활용도가 낮은 필터(Underutilized Filters)를 식별하는 데도 도움을 줄 수 있다. 다양한 입력에 대해 거의 0에 가까운 활성화값을 지속적으로 생성하는 채널은 현재 모델의 동작에 거의 기여하지 않을 수 있다. 그러나 단일 이미지에서 활성화가 낮다는 사실만으로 해당 필터가 비활성 상태라고 결론 내릴 수는 없다. 아키텍처를 수정하거나 가지치기(Pruning)를 고려하기 전에 대표 데이터셋, 관련 클래스, 다양한 운영 조건에서 그 중요성을 평가해야 한다.

서로 다른 입력 이미지의 특징 맵을 비교하는 것도 유용한 관점을 제공한다. 동일한 클래스에 속하는 여러 이미지에서 특정 채널이 공통된 시각적 특성에 일관되게 반응하는지 조사할 수 있다. 서로 다른 클래스에 속하는 이미지에서는 활성화 패턴의 차이를 통해 네트워크가 시각적 범주를 어떻게 구분하는지 확인할 수 있다. 이러한 분석은 네트워크가 클래스와 관련된 특징을 학습하는지, 아니면 데이터셋에 존재하는 의도하지 않은 유사성에 의존하는지 식별하는 데 특히 유용하다.

특징 맵 시각화는 이미지 전처리(Image Preprocessing)와 데이터 증강(Data Augmentation)의 영향을 조사하는 데도 유용하다. 크기 조정, 정규화, 크롭(Cropping), 색상 변환(Color Transformations), 기하학적 증강(Geometric Augmentation)은 합성곱 계층에서 생성되는 활성화 패턴을 변화시킬 수 있다. 원본 이미지와 변환된 이미지에서 생성된 특징 맵을 비교하면 연구자는 예상되는 입력 변화에도 네트워크가 의미 있는 반응을 유지하는지 조사할 수 있다. 이를 통해 표현 안정성(Representation Stability)과 입력 변환에 대한 민감도(Sensitivity to Input Transformations)에 관한 정성적 근거를 확보할 수 있다.

또 다른 중요한 응용 분야는 서로 다른 환경 조건에서 특징 맵을 조사하는 것이다. 산업 검사(Industrial Inspection)에서는 조명 변화, 카메라 노출(Camera Exposure), 표면 반사율(Surface Reflectivity), 배경의 형태가 합성곱 활성화에 영향을 줄 수 있다. 결함 특성보다는 조명 패턴에 지나치게 의존하는 모델은 이미지 획득 조건이 변할 때 눈에 띄게 다른 반응을 생성할 수 있다. 특징 맵 비교는 이러한 의존성을 식별하고 데이터셋의 다양성과 전처리 전략을 개선하는 데 도움을 줄 수 있다.

필터 및 특징 맵 시각화는 서로 다른 CNN 아키텍처를 비교하는 데도 활용할 수 있다. 연구자는 VGG, ResNet, DenseNet, MobileNet, EfficientNet과 같은 네트워크가 각기 다른 단계에서 내부 표현을 어떻게 형성하는지 조사할 수 있다. 합성곱 구조, 채널 구성(Channel Configurations), 계산 전략(Computational Strategies)이 서로 다른 아키텍처는 각기 다른 활성화 분포를 생성할 수 있다. 이러한 비교는 아키텍처의 동작을 설명하는 데 도움을 줄 수 있지만, 시각적인 차이만으로 특정 아키텍처가 더 우수한 표현을 학습한다고 확정할 수는 없다.

전이 학습(Transfer Learning)에서는 시각화를 통해 미세 조정(Fine-Tuning) 과정에서 사전 학습된 합성곱 특징(Pretrained Convolutional Features)이 어떻게 변화하는지 조사할 수 있다. 초기 계층은 대규모 데이터셋에서 학습한 일반적인 시각적 특성을 유지할 수 있으며, 심층 계층은 대상 도메인(Target Domain)에 더 강하게 적응할 수 있다. 미세 조정 전후의 특징 맵을 비교하면 모델이 특수한 시각적 특성을 더 잘 반영하는 반응을 형성했는지 확인할 수 있다. 이는 자연 이미지 기반 백본(Natural-Image Backbones)을 의료 영상, 산업 검사, 로봇 인식(Robotic Perception) 분야에 적용할 때 특히 유용하다.

이러한 유용성에도 불구하고 필터 및 특징 맵 시각화에는 여러 가지 한계가 존재한다. 시각적으로 식별 가능한 필터가 반드시 네트워크에서 효과적으로 활용된다는 것을 의미하지는 않으며, 겉으로 보기에 구조화되지 않은 필터도 유용한 표현에 기여할 수 있다. 마찬가지로 강한 특징 맵 활성화가 특정 예측에 해당 영역이 책임이 있다는 것을 자동으로 의미하지는 않는다. 활성화값은 전체 계산 경로(Computational Pathway) 및 모델의 최종 출력과 관련하여 해석해야 한다.

공간 해상도(Spatial Resolution)도 중요한 한계 중 하나이다. 풀링(Pooling), 스트라이드 합성곱(Strided Convolution), 기타 다운샘플링 연산(Downsampling Operations)은 특징 맵의 공간적 차원을 점진적으로 감소시킨다. 그 결과 심층 활성화는 정확한 객체 경계보다는 넓은 영역을 표현할 수 있다. 특징 맵을 원본 이미지 크기에 맞게 확대할 때 보간(Interpolation)이 추가적인 시각적 효과를 발생시킨다. 따라서 확대된 특징 맵은 정확한 위치 정보라기보다는 근사적인 공간 표현(Approximate Spatial Representations)으로 이해해야 한다.

시각화 결과는 수치 정밀도(Numerical Precision), 활성화 스케일링(Activation Scaling), 표시 정규화(Display Normalization)의 영향을 받을 수도 있다. 모든 채널에 독립적인 정규화를 적용하면 원래의 크기가 상당히 다른 약한 반응도 시각적으로 두드러져 보일 수 있다. 반대로 공통 강도 척도(Shared Intensity Scale)를 사용하면 일부 채널이 거의 비활성화된 것처럼 보일 수 있다. 신뢰할 수 있는 시각화 작업 흐름에서는 정규화 방법을 문서화하고 정량적 비교를 위해 원래의 활성화 통계를 보존해야 한다.

실제 CNN 개발에서는 시각화를 완전한 설명 기법으로 취급하기보다는 다른 해석 가능성 기법과 결합해야 한다. 필터 및 특징 맵 분석은 살리언시 맵(Saliency Maps), Grad-CAM, Grad-CAM++, 가림 민감도(Occlusion Sensitivity)로 보완할 수 있다. 이러한 방법은 입력 민감도(Input Sensitivity), 클래스별 공간적 관련성(Class-Specific Spatial Relevance), 이미지 영역이 모델 예측에 미치는 영향에 대해 서로 다른 관점을 제공한다. 이들을 결합하면 학습된 표현이 분류 또는 탐지 결과와 어떻게 연결되는지 보다 종합적으로 이해할 수 있다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 필터 및 특징 맵 시각화는 실제 환경에서 작동하는 인식 모델을 조사하는 데 도움을 줄 수 있다. 카메라 기반 인식 네트워크는 모션 블러(Motion Blur), 부분 가림(Partial Occlusion), 조명 변화, 반사 표면, 익숙하지 않은 객체와 마주할 수 있다. 이러한 조건에서 내부 활성화값을 조사하면 엔지니어는 시각적 표현이 환경 변화에 어떻게 반응하는지, 그리고 후속 추적(Tracking), 계획(Planning), 제어(Control) 모듈에 중요한 인식 특징이 지속적으로 제공되는지 확인할 수 있다.

궁극적으로 필터 및 특징 맵 시각화는 합성곱 신경망의 내부 동작을 이해하기 위한 필수적인 기반을 제공한다. 학습된 합성곱 가중치(Convolutional Weights), 계층별 활성화값(Layer-Wise Activations), 채널 반응(Channel Responses), 계층적 특징 변환(Hierarchical Feature Transformations)을 조사함으로써 연구자는 CNN이 원시 이미지 정보를 점점 더 복잡한 표현으로 변환하는 과정을 분석할 수 있다. 이러한 기법을 정량적 분석(Quantitative Analysis), 통제된 실험(Controlled Experiments), 기타 해석 가능성 방법과 결합하면 보다 체계적인 디버깅, 아키텍처 평가, 신뢰할 수 있는 컴퓨터 비전 시스템 개발을 지원할 수 있다.

## 12.02 Saliency Maps [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Saliency maps are an important interpretability technique for investigating how convolutional neural networks (CNNs) respond to individual regions and pixels of an input image. They provide a visual representation of the sensitivity of a model\'s prediction to changes in input values. By identifying image locations that have a strong influence on a selected output, saliency maps help researchers examine which visual information contributes to a model\'s decision.

In a conventional CNN inference process, an input image passes through multiple convolutional layers, activation functions, pooling operations, and classification layers before producing a prediction. Although the final output may provide class probabilities or confidence scores, it does not directly explain which parts of the original image influenced the result. Saliency analysis addresses this limitation by examining the relationship between input pixels and the model\'s output through gradient information.

The fundamental principle behind saliency maps is input sensitivity. A model prediction is a mathematical function of its input image and learned parameters. If a small change in a particular pixel or image region produces a significant change in the prediction score, that location may contain information relevant to the model\'s decision. Saliency methods estimate this sensitivity by calculating derivatives of an output score with respect to the input image.

Let an input image be represented by \\\\(X\\\\), and let a trained CNN produce a prediction score \\\\(S_c(X)\\\\) for a target class \\\\(c\\\\). A basic saliency map is calculated using the gradient of the target score with respect to the input pixels. Mathematically, this relationship can be expressed as \\\\(\\frac{\\partial S_c}{\\partial X}\\\\). The resulting gradient tensor describes how sensitive the selected class score is to small changes in individual input values.

For an RGB image, the input gradient contains information across three color channels. Each pixel therefore has multiple gradient components corresponding to red, green, and blue values. To obtain a two-dimensional saliency representation, these channel-wise gradients are commonly combined using absolute values, maximum magnitude, or other aggregation methods. The resulting map provides an approximate spatial indication of input sensitivity.

The interpretation of gradient magnitude is important. A large gradient indicates that a small change in the corresponding input value may produce a relatively large local change in the target score. A small gradient indicates lower local sensitivity under the current input conditions. However, gradient magnitude does not directly measure the semantic importance of an object or prove that a highlighted region is the causal reason for a prediction.

The simplest gradient-based approach is often called vanilla saliency or input-gradient visualization. It calculates the gradient of a selected class score with respect to the input image and displays the resulting values as an intensity map. This method is computationally efficient because it requires a forward pass and a backward pass through the network. It also provides relatively fine-grained spatial information because gradients are calculated directly at the input resolution.

Despite its simplicity, vanilla saliency has several limitations. Raw gradients can be noisy, fragmented, or visually difficult to interpret. Small changes in input values, network parameters, or numerical precision may produce substantial differences in the resulting maps. In addition, gradients describe local sensitivity rather than the complete relationship between an image and a prediction. Consequently, a visually prominent region should not automatically be treated as a reliable explanation.

One important extension is guided backpropagation. This technique modifies the backward propagation behavior of ReLU activation functions so that only positive gradients are propagated through units that also have positive forward activations. By restricting the backward signal, guided backpropagation often produces sharper and more visually detailed maps than standard input gradients. These maps can emphasize edges, textures, and fine visual structures associated with active network pathways.

However, guided backpropagation introduces a distinction between visualization quality and explanation faithfulness. Its modified backward rules do not represent the exact gradient of the original model function. As a result, visually appealing guided maps may not accurately reflect how the model\'s output changes under parameter modifications. Researchers should therefore distinguish between methods designed to produce detailed visual patterns and methods intended to measure prediction sensitivity.

Another related technique is SmoothGrad, which reduces visual noise by averaging saliency maps generated from multiple slightly perturbed versions of the same input image. Small amounts of Gaussian noise are added to the original image, and gradients are calculated for each noisy sample. The resulting gradient maps are then averaged to produce a smoother representation. This approach reduces sensitivity to individual gradient fluctuations and can reveal more stable response patterns.

The number of noisy samples and the magnitude of the added noise influence SmoothGrad results. Too little noise may provide limited smoothing, while excessive noise may change important image characteristics and introduce responses that are not representative of the original input. Selecting suitable noise parameters requires experimentation and consistent evaluation. SmoothGrad should be considered a smoothing strategy rather than a guarantee of explanation correctness.

Integrated Gradients provides another important approach to attribution. Instead of calculating sensitivity only at the original input, it evaluates gradients along a continuous path between a baseline image and the actual input image. The accumulated gradients estimate how much individual input features contribute to the difference between the model\'s output for the input and its output for the baseline.

The baseline represents a reference input, such as a black image or another suitable neutral representation. Integrated Gradients calculates intermediate inputs between this baseline and the original image, evaluates gradients at multiple points, and aggregates the results. This procedure helps address some limitations of ordinary gradients, particularly when gradients become small due to saturation in nonlinear activation functions.

The choice of baseline is a critical factor in Integrated Gradients. A black image may be appropriate for some image classification tasks, but it may not represent a meaningful absence of information in every application. Medical images, industrial inspection images, and thermal images can have different background characteristics and acquisition conventions. Therefore, baseline selection should reflect the data domain and the intended interpretation.

Integrated Gradients is associated with useful theoretical properties, including sensitivity and implementation invariance under specified conditions. Its attribution values can be interpreted in relation to the difference between the model outputs for the input and baseline. However, these properties do not eliminate all interpretability challenges. The selected baseline, numerical approximation, and behavior of the model still influence the resulting explanation.

Another gradient-based method is gradient-weighted attribution at the input level. Instead of relying only on raw pixel gradients, researchers can combine gradients with input values or other transformation terms to estimate feature contributions. Such methods provide different interpretations of importance and can emphasize input features that are both present and sensitive to model output changes. The exact formulation must be considered carefully because different attribution definitions may produce different results.

Saliency maps are particularly useful for investigating whether a CNN focuses on relevant image regions. In an object classification task, a model intended to recognize an animal should ideally respond to visual characteristics of the animal rather than unrelated background elements. A saliency map can reveal whether the model\'s strongest responses are concentrated around the object, its distinctive parts, or environmental features that may represent unintended shortcuts.

In industrial inspection, saliency analysis can help investigate whether a defect classification model responds to actual product abnormalities. For example, when identifying surface scratches, the highlighted regions can be compared with the annotated defect locations. If the map repeatedly emphasizes product edges, labels, fixtures, or background textures instead of the defect itself, this may indicate that the model has learned unintended correlations. Such findings can guide dataset improvement and additional experiments.

In medical imaging, saliency maps can provide an additional perspective on the image regions associated with a diagnostic prediction. Researchers may compare highlighted areas with expert annotations, known anatomical structures, or clinically relevant findings. However, saliency maps should not be treated as diagnostic evidence by themselves. A model can highlight plausible anatomical regions while still producing an incorrect prediction, and medical interpretation requires appropriate clinical validation.

For object detection models, saliency analysis requires careful selection of the output being investigated. A detector may produce multiple bounding boxes, class scores, and objectness values. Researchers must specify whether the objective is to investigate a particular class score, a selected detection, or another output component. Without a clearly defined target, the resulting gradient map may combine information from multiple predictions and become difficult to interpret.

For semantic segmentation, saliency can be calculated with respect to the predicted score of a selected class at a particular pixel or across a selected region. This allows researchers to investigate which input locations influence a specific segmentation decision. Such analysis is valuable when studying boundary errors, confusion between similar categories, or incorrect segmentation of small objects. The spatial relationship between the input and the segmentation output must be preserved during interpretation.

A practical implementation of saliency maps begins by selecting a trained model, an input image, and a target class. The model must be configured so that gradient computation remains enabled, even when it is otherwise placed in evaluation mode. The input tensor should have the same preprocessing and normalization used during normal inference. Gradients must be calculated with respect to the input tensor rather than only with respect to the model parameters.

In PyTorch, the input tensor is typically configured with \`requires_grad=True\` before the forward pass. After obtaining the target class score, the gradient is calculated through backward propagation. The resulting input gradient can then be detached from the computational graph, converted into a NumPy array, and processed for visualization. Researchers should clear existing gradients where appropriate to avoid accidentally combining information from previous backward operations.

In TensorFlow and Keras, gradient-based saliency can be implemented using \`tf.GradientTape\`. The input tensor is watched during the forward computation, and the selected output score is used to calculate gradients with respect to the input. The resulting tensor can be converted into a spatial intensity map after channel aggregation and normalization. Both frameworks provide mechanisms for implementing standard saliency and more advanced gradient-based attribution methods.

Target selection is one of the most important implementation decisions. In a multi-class classification model, the predicted class may be selected automatically, but researchers may also investigate a specific alternative class. Comparing saliency maps for different classes can reveal whether the model uses different image regions to distinguish between competing categories. This is especially useful when analyzing confusing predictions and class-level decision boundaries.

For a reliable comparison, saliency maps should be generated using consistent preprocessing, gradient aggregation, normalization, and display settings. Independently normalizing every map can make weak responses appear as strong as important responses, potentially creating misleading visual comparisons. When comparing different images, classes, or models, researchers should consider shared scales and retain the original gradient magnitudes for quantitative analysis.

Saliency maps can also support robustness analysis. Researchers can apply controlled transformations such as brightness changes, small rotations, noise injection, or partial occlusion and observe how attribution patterns change. If minor transformations produce completely different saliency patterns while the model prediction remains unchanged, the explanation may be unstable. Conversely, consistent attribution patterns across reasonable variations may provide evidence of more stable model behavior.

Another important evaluation approach involves parameter and model randomization tests. A meaningful saliency method should respond to changes in learned model parameters and should not simply reproduce recognizable image structures independently of the trained model. Researchers can progressively randomize model layers and compare the resulting maps with those generated by the trained network. If the explanations remain almost unchanged, this may indicate that the method is not sufficiently sensitive to learned parameters.

Input randomization provides a complementary test. By replacing the original image with randomized input values, researchers can examine whether the saliency map changes in a manner consistent with the loss of meaningful visual information. These tests are important because some visualization methods can generate visually plausible patterns even when the relationship between the model\'s learned behavior and the explanation is weak.

Despite their usefulness, saliency maps have several fundamental limitations. Gradients measure local changes around a particular input rather than explaining the entire decision process. Deep networks contain nonlinear operations and complex interactions among channels, layers, and features. A local gradient cannot fully describe these interactions or establish that a particular visual region is the sole reason for a prediction.

Gradient saturation is another challenge. When activation functions operate in saturated regions, gradients may become extremely small even when the corresponding input features are important to the model\'s prediction. This can cause vanilla saliency to underestimate the contribution of certain image regions. Techniques such as Integrated Gradients and SmoothGrad attempt to address specific aspects of this problem, but they introduce their own assumptions and parameter choices.

Saliency maps may also be affected by the architecture and implementation details of the model. Different activation functions, normalization layers, residual connections, and preprocessing pipelines can influence gradient propagation. Consequently, saliency maps generated by different architectures should not be compared without considering their computational structures and experimental settings.

Another limitation concerns the difference between correlation and causation. A region with a strong gradient may be associated with a prediction, but this does not prove that the region is a causally necessary feature. To investigate causal relevance more directly, researchers can combine saliency analysis with occlusion experiments, counterfactual image modifications, and controlled input interventions. These complementary methods help determine whether changing a highlighted region actually changes the model\'s behavior.

In robotics and Physical AI systems, saliency maps can help engineers investigate the visual information used by perception networks under changing environmental conditions. A mobile robot may encounter shadows, reflective surfaces, moving objects, partial occlusions, or unfamiliar environments. Comparing saliency patterns across these conditions can reveal whether the perception system consistently focuses on relevant objects and environmental structures. This analysis can contribute to more reliable perception before information is passed to tracking, planning, and control modules.

For production systems, saliency analysis should be incorporated into a broader monitoring and evaluation workflow. Engineers can periodically examine explanations for representative samples, difficult cases, unexpected predictions, and samples collected under new operating conditions. Changes in attribution patterns may provide clues about data drift, changes in image acquisition conditions, or emerging model weaknesses. However, attribution changes should be investigated alongside prediction metrics and actual operational outcomes rather than treated as independent evidence of model failure.

Ultimately, saliency maps provide an important connection between numerical model predictions and the visual information contained in input images. By calculating input gradients, applying smoothing strategies, integrating gradients along reference paths, and comparing attribution patterns across different conditions, researchers can investigate how CNN predictions depend on individual image regions. When combined with filter visualization, feature map analysis, Grad-CAM, occlusion sensitivity, and quantitative validation, saliency methods become valuable tools for developing more understandable, reliable, and trustworthy computer vision systems.

살리언시 맵(Saliency Maps)은 합성곱 신경망(Convolutional Neural Networks, CNNs)이 입력 이미지의 개별 영역과 픽셀에 어떻게 반응하는지 조사하기 위한 중요한 해석 가능성(Interpretability) 기법이다. 살리언시 맵은 입력값의 변화에 대한 모델 예측의 민감도(Sensitivity)를 시각적으로 표현한다. 선택된 출력에 강한 영향을 미치는 이미지 위치를 식별함으로써, 살리언시 맵은 어떤 시각 정보가 모델의 의사결정에 기여하는지 연구자가 조사할 수 있도록 지원한다.

일반적인 CNN 추론 과정(Conventional CNN Inference Process)에서는 입력 이미지가 여러 합성곱 계층(Convolutional Layers), 활성화 함수(Activation Functions), 풀링 연산(Pooling Operations), 분류 계층(Classification Layers)을 통과한 후 예측 결과를 생성한다. 최종 출력은 클래스 확률(Class Probabilities)이나 신뢰도 점수(Confidence Scores)를 제공할 수 있지만, 원본 이미지의 어떤 부분이 결과에 영향을 미쳤는지를 직접 설명하지는 않는다. 살리언시 분석(Saliency Analysis)은 기울기 정보(Gradient Information)를 통해 입력 픽셀과 모델 출력 사이의 관계를 조사함으로써 이러한 한계를 보완한다.

살리언시 맵의 기본 원리는 입력 민감도(Input Sensitivity)이다. 모델의 예측은 입력 이미지와 학습된 매개변수(Learned Parameters)에 대한 수학적 함수로 표현된다. 특정 픽셀이나 이미지 영역의 작은 변화가 예측 점수(Prediction Score)에 상당한 변화를 일으킨다면, 해당 위치에는 모델의 의사결정과 관련된 정보가 포함되어 있을 가능성이 있다. 살리언시 기법은 모델 출력 점수에 대한 입력 이미지의 미분값을 계산하여 이러한 민감도를 추정한다.

입력 이미지가 \\\\(X\\\\)로 표현되고 학습된 CNN이 대상 클래스 \\\\(c\\\\)에 대한 예측 점수 \\\\(S_c(X)\\\\)를 생성한다고 가정하자. 기본적인 살리언시 맵은 입력 픽셀에 대한 대상 점수의 기울기(Gradient)를 사용하여 계산한다. 수학적으로 이러한 관계는 \\\\(\\frac{\\partial S_c}{\\partial X}\\\\)로 표현할 수 있다. 이렇게 생성된 기울기 텐서(Gradient Tensor)는 개별 입력값의 작은 변화에 대해 선택된 클래스 점수가 얼마나 민감하게 반응하는지 나타낸다.

RGB 이미지의 경우 입력 기울기는 세 가지 색상 채널(Color Channels)에 대한 정보를 포함한다. 따라서 각 픽셀은 빨간색, 녹색, 파란색 값에 대응하는 여러 기울기 성분을 갖는다. 2차원 살리언시 표현을 얻기 위해 이러한 채널별 기울기는 일반적으로 절댓값(Absolute Values), 최대 크기(Maximum Magnitude) 또는 기타 집계 방법(Aggregation Methods)을 사용하여 결합한다. 이렇게 생성된 맵은 입력 민감도를 공간적으로 근사하여 보여준다.

기울기 크기(Gradient Magnitude)를 해석하는 것은 중요하다. 큰 기울기는 해당 입력값의 작은 변화가 대상 점수에 상대적으로 큰 국소적 변화(Local Change)를 일으킬 수 있음을 의미한다. 작은 기울기는 현재 입력 조건에서 국소적인 민감도가 낮다는 것을 나타낸다. 그러나 기울기 크기가 객체의 의미론적 중요성(Semantic Importance)을 직접 측정하거나, 강조된 영역이 예측의 인과적 원인(Causal Reason)임을 증명하는 것은 아니다.

가장 단순한 기울기 기반 접근 방식은 일반적으로 기본 살리언시(Vanilla Saliency) 또는 입력 기울기 시각화(Input-Gradient Visualization)라고 불린다. 이 방법은 선택된 클래스 점수에 대한 입력 이미지의 기울기를 계산하고, 그 결과를 강도 맵(Intensity Map)으로 표시한다. 이 방법은 네트워크를 통한 순전파(Forward Pass)와 역전파(Backward Pass)만 필요하므로 계산 효율성이 높다. 또한 입력 해상도에서 직접 기울기를 계산하기 때문에 비교적 세밀한 공간 정보를 제공한다.

단순성에도 불구하고 기본 살리언시에는 여러 가지 한계가 존재한다. 원시 기울기(Raw Gradients)는 노이즈가 많거나 단편적일 수 있으며, 시각적으로 해석하기 어려울 수 있다. 입력값, 네트워크 매개변수 또는 수치 정밀도(Numerical Precision)의 작은 변화만으로도 결과 맵이 크게 달라질 수 있다. 또한 기울기는 이미지와 예측 사이의 전체적인 관계가 아니라 국소적 민감도를 설명한다. 따라서 시각적으로 두드러지는 영역을 자동으로 신뢰할 수 있는 설명으로 간주해서는 안 된다.

중요한 확장 기법 중 하나는 가이드 역전파(Guided Backpropagation)이다. 이 기법은 ReLU(Rectified Linear Unit) 활성화 함수의 역전파 동작을 수정하여 순전파 활성화값이 양수인 유닛을 통과하는 양의 기울기만 전달한다. 역방향 신호(Backward Signal)를 제한함으로써 가이드 역전파는 표준 입력 기울기보다 더 선명하고 시각적으로 세밀한 맵을 생성하는 경우가 많다. 이러한 맵은 활성화된 네트워크 경로와 관련된 에지, 텍스처, 세부적인 시각 구조를 강조할 수 있다.

그러나 가이드 역전파는 시각화 품질(Visualization Quality)과 설명 충실도(Explanation Faithfulness) 사이에 차이를 발생시킨다. 수정된 역전파 규칙은 원래 모델 함수의 정확한 기울기를 나타내지 않는다. 따라서 시각적으로 매력적인 가이드 맵이 매개변수 변경에 따라 모델 출력이 어떻게 변화하는지를 정확하게 반영하지 않을 수 있다. 연구자는 세밀한 시각적 패턴을 생성하도록 설계된 방법과 예측 민감도를 측정하기 위한 방법을 구분해야 한다.

이와 관련된 또 다른 기법은 SmoothGrad이다. 이 방법은 동일한 입력 이미지에 약간의 노이즈를 추가한 여러 입력으로부터 살리언시 맵을 생성하고 평균을 계산하여 시각적 노이즈를 줄인다. 원본 이미지에 소량의 가우시안 노이즈(Gaussian Noise)를 추가하고, 각각의 노이즈가 포함된 샘플에 대해 기울기를 계산한다. 이후 생성된 기울기 맵을 평균화하여 더 부드러운 표현을 얻는다. 이 접근 방식은 개별 기울기의 변동에 대한 민감도를 줄이고 보다 안정적인 반응 패턴을 드러낼 수 있다.

노이즈가 추가된 샘플의 수와 노이즈 크기는 SmoothGrad 결과에 영향을 미친다. 노이즈가 너무 적으면 평활화 효과(Smoothing Effect)가 제한적일 수 있으며, 지나치게 많은 노이즈는 중요한 이미지 특성을 변화시키고 원본 입력을 대표하지 않는 반응을 유발할 수 있다. 적절한 노이즈 매개변수(Noise Parameters)를 선택하려면 실험과 일관된 평가가 필요하다. SmoothGrad는 설명의 정확성을 보장하는 방법이라기보다는 평활화 전략(Smoothing Strategy)으로 이해해야 한다.

통합 기울기(Integrated Gradients)는 특징 기여도(Attribution)를 계산하기 위한 또 다른 중요한 접근 방식이다. 원본 입력에서만 민감도를 계산하는 대신 기준 이미지(Baseline Image)와 실제 입력 이미지 사이의 연속적인 경로를 따라 기울기를 평가한다. 누적된 기울기는 입력에 대한 모델 출력과 기준 이미지에 대한 모델 출력 사이의 차이에 개별 입력 특징이 얼마나 기여하는지 추정한다.

기준 이미지(Baseline)는 검은색 이미지나 적절한 중립적 표현(Neutral Representation)과 같은 참조 입력을 의미한다. 통합 기울기는 기준 이미지와 원본 이미지 사이의 중간 입력을 계산하고, 여러 지점에서 기울기를 평가한 다음 그 결과를 집계한다. 이러한 절차는 특히 비선형 활성화 함수(Nonlinear Activation Functions)에서 기울기가 포화(Saturation)되어 작아지는 경우와 같이 일반적인 기울기 방식의 일부 한계를 보완하는 데 도움을 준다.

통합 기울기에서 기준 이미지의 선택은 매우 중요한 요소이다. 검은색 이미지는 일부 이미지 분류 작업에 적합할 수 있지만, 모든 응용 분야에서 정보가 존재하지 않는 상태를 의미 있게 표현하지는 않는다. 의료 영상(Medical Images), 산업 검사 이미지(Industrial Inspection Images), 열화상 이미지(Thermal Images)는 서로 다른 배경 특성과 이미지 획득 규칙을 가질 수 있다. 따라서 기준 이미지는 데이터 도메인(Data Domain)과 의도한 해석 목적을 반영하여 선택해야 한다.

통합 기울기는 민감도(Sensitivity)와 지정된 조건에서의 구현 불변성(Implementation Invariance)을 포함한 유용한 이론적 특성과 관련이 있다. 이 방법의 기여도 값은 입력과 기준 이미지에 대한 모델 출력의 차이와 관련하여 해석할 수 있다. 그러나 이러한 특성이 모든 해석 가능성 문제를 제거하는 것은 아니다. 선택된 기준 이미지, 수치적 근사(Numerical Approximation), 모델의 동작은 여전히 최종 설명 결과에 영향을 미친다.

또 다른 기울기 기반 방법은 입력 수준의 기울기 가중 기여도(Gradient-Weighted Attribution at the Input Level)이다. 이 방법은 원시 픽셀 기울기에만 의존하는 대신, 기울기와 입력값 또는 다른 변환 항을 결합하여 특징 기여도를 추정한다. 이러한 방법은 중요성에 대한 서로 다른 해석을 제공하며, 모델 출력 변화에 민감하면서 실제로 입력에 존재하는 특징을 강조할 수 있다. 다만 서로 다른 기여도 정의는 서로 다른 결과를 생성할 수 있으므로 정확한 수학적 구성을 신중하게 고려해야 한다.

살리언시 맵은 CNN이 관련성 있는 이미지 영역에 집중하는지 조사하는 데 특히 유용하다. 객체 분류 작업(Object Classification Task)에서 동물을 인식하도록 설계된 모델은 관련 없는 배경 요소보다 동물의 시각적 특성에 반응하는 것이 바람직하다. 살리언시 맵은 모델의 강한 반응이 객체 자체, 특징적인 객체 부분 또는 의도하지 않은 지름길 학습을 유발할 수 있는 환경적 특징에 집중되어 있는지 보여줄 수 있다.

산업 검사(Industrial Inspection)에서 살리언시 분석은 결함 분류 모델(Defect Classification Model)이 실제 제품의 이상에 반응하는지 조사하는 데 도움을 줄 수 있다. 예를 들어 표면 긁힘(Surface Scratches)을 식별하는 경우 강조된 영역을 어노테이션된 결함 위치와 비교할 수 있다. 맵이 실제 결함이 아니라 제품 가장자리, 라벨, 고정 장치(Fixtures), 배경 텍스처를 반복적으로 강조한다면 모델이 의도하지 않은 상관관계를 학습했을 가능성이 있다. 이러한 결과는 데이터셋 개선과 추가 실험의 방향을 설정하는 데 활용할 수 있다.

의료 영상(Medical Imaging)에서 살리언시 맵은 진단 예측(Diagnostic Prediction)과 관련된 이미지 영역을 추가적인 관점에서 조사할 수 있도록 한다. 연구자는 강조된 영역을 전문가의 어노테이션, 알려진 해부학적 구조(Anatomical Structures), 임상적으로 관련된 소견과 비교할 수 있다. 그러나 살리언시 맵 자체를 진단의 증거로 취급해서는 안 된다. 모델이 그럴듯한 해부학적 영역을 강조하면서도 잘못된 예측을 생성할 수 있으며, 의료 분야에서는 적절한 임상적 검증(Clinical Validation)이 필요하다.

객체 탐지 모델(Object Detection Models)에서는 조사 대상 출력을 신중하게 선택해야 한다. 탐지 모델은 여러 경계 상자(Bounding Boxes), 클래스 점수(Class Scores), 객체성 점수(Objectness Scores)를 생성할 수 있다. 연구자는 특정 클래스 점수, 선택된 탐지 결과 또는 다른 출력 요소 중 무엇을 조사할 것인지 명확하게 지정해야 한다. 대상이 명확하게 정의되지 않으면 생성된 기울기 맵이 여러 예측의 정보를 결합하여 해석하기 어려워질 수 있다.

의미론적 분할(Semantic Segmentation)에서는 특정 픽셀의 예측 클래스 점수 또는 선택된 영역 전체의 점수를 기준으로 살리언시를 계산할 수 있다. 이를 통해 특정 분할 결정에 어떤 입력 위치가 영향을 미치는지 조사할 수 있다. 이러한 분석은 경계 오류(Boundary Errors), 유사한 범주 간의 혼동, 작은 객체의 잘못된 분할을 연구할 때 유용하다. 해석 과정에서는 입력과 분할 출력 사이의 공간적 관계를 유지해야 한다.

실제 살리언시 맵 구현은 학습된 모델, 입력 이미지, 대상 클래스를 선택하는 것에서 시작한다. 일반적으로 평가 모드에 있더라도 기울기 계산이 활성화되도록 모델을 설정해야 한다. 입력 텐서(Input Tensor)는 일반적인 추론에 사용되는 것과 동일한 전처리 및 정규화 과정을 거쳐야 한다. 기울기는 모델 매개변수에 대해서만 계산하는 것이 아니라 입력 텐서에 대해 계산해야 한다.

PyTorch에서는 일반적으로 순전파를 수행하기 전에 입력 텐서에 \`requires_grad=True\`를 설정한다. 대상 클래스 점수를 얻은 후 역전파를 통해 기울기를 계산한다. 생성된 입력 기울기는 이후 계산 그래프에서 분리하고 NumPy 배열로 변환하여 시각화에 사용할 수 있다. 이전 역전파 연산의 기울기가 의도치 않게 결합되는 것을 방지하기 위해 필요한 경우 기존 기울기를 초기화해야 한다.

TensorFlow와 Keras에서는 \`tf.GradientTape\`를 사용하여 기울기 기반 살리언시를 구현할 수 있다. 순전파 계산 과정에서 입력 텐서를 감시하도록 설정하고, 선택된 출력 점수를 사용하여 입력에 대한 기울기를 계산한다. 이후 채널별 집계와 정규화를 수행하여 생성된 텐서를 공간적 강도 맵으로 변환할 수 있다. 두 프레임워크 모두 기본 살리언시와 더욱 발전된 기울기 기반 기여도 기법을 구현할 수 있는 기능을 제공한다.

대상 선택(Target Selection)은 구현 과정에서 가장 중요한 결정 중 하나이다. 다중 클래스 분류 모델(Multi-Class Classification Model)에서는 예측된 클래스를 자동으로 선택할 수 있지만, 연구자는 특정한 다른 클래스를 조사할 수도 있다. 서로 다른 클래스에 대한 살리언시 맵을 비교하면 모델이 경쟁하는 범주를 구분하기 위해 서로 다른 이미지 영역을 사용하는지 확인할 수 있다. 이는 혼동되는 예측(Confusing Predictions)과 클래스 수준 의사결정 경계(Class-Level Decision Boundaries)를 분석할 때 특히 유용하다.

신뢰할 수 있는 비교를 위해 살리언시 맵은 일관된 전처리, 기울기 집계, 정규화, 표시 설정을 사용하여 생성해야 한다. 각 맵을 독립적으로 정규화하면 약한 반응도 강한 반응만큼 두드러져 보일 수 있으므로 오해를 유발하는 시각적 비교가 발생할 수 있다. 서로 다른 이미지, 클래스, 모델을 비교할 때는 공통 척도(Shared Scales)를 고려하고 정량적 분석을 위해 원래의 기울기 크기를 보존해야 한다.

살리언시 맵은 강건성 분석(Robustness Analysis)에도 활용할 수 있다. 연구자는 밝기 변화(Brightness Changes), 작은 회전(Small Rotations), 노이즈 주입(Noise Injection), 부분 가림(Partial Occlusion)과 같은 통제된 변환을 적용하고 기여도 패턴이 어떻게 변화하는지 관찰할 수 있다. 모델의 예측은 변하지 않는데 사소한 입력 변환만으로 살리언시 패턴이 완전히 달라진다면 설명이 불안정할 가능성이 있다. 반대로 합리적인 입력 변화에도 기여도 패턴이 일관되게 유지된다면 보다 안정적인 모델 동작의 근거가 될 수 있다.

또 다른 중요한 평가 방법은 매개변수 및 모델 무작위화 테스트(Parameter and Model Randomization Tests)이다. 의미 있는 살리언시 기법은 학습된 모델 매개변수의 변화에 반응해야 하며, 학습된 모델과 독립적으로 인식 가능한 이미지 구조만 재현해서는 안 된다. 연구자는 네트워크 계층을 점진적으로 무작위화하고, 그 결과 생성된 맵을 학습된 네트워크에서 생성된 맵과 비교할 수 있다. 설명 결과가 거의 변하지 않는다면 해당 방법이 학습된 매개변수에 충분히 민감하지 않을 가능성이 있다.

입력 무작위화(Input Randomization)는 이를 보완하는 검사 방법이다. 원본 이미지를 무작위 입력값으로 대체함으로써 의미 있는 시각 정보가 사라졌을 때 살리언시 맵이 이에 부합하는 방식으로 변화하는지 조사할 수 있다. 일부 시각화 방법은 모델의 학습된 동작과 설명 사이의 관계가 약하더라도 시각적으로 그럴듯한 패턴을 생성할 수 있기 때문에 이러한 검사가 중요하다.

유용성에도 불구하고 살리언시 맵에는 몇 가지 근본적인 한계가 존재한다. 기울기는 특정 입력 주변의 국소적인 변화를 측정할 뿐, 전체적인 의사결정 과정을 설명하지는 않는다. 심층 신경망은 비선형 연산(Nonlinear Operations)과 채널, 계층, 특징 사이의 복잡한 상호작용으로 구성된다. 국소 기울기만으로는 이러한 상호작용을 완전히 설명하거나 특정 시각 영역이 예측의 유일한 원인이라고 입증할 수 없다.

기울기 포화(Gradient Saturation)도 또 다른 문제이다. 활성화 함수가 포화 영역에서 작동하면 해당 입력 특징이 모델 예측에 중요하더라도 기울기가 매우 작아질 수 있다. 이로 인해 기본 살리언시는 특정 이미지 영역의 기여도를 과소평가할 수 있다. 통합 기울기(Integrated Gradients)와 SmoothGrad와 같은 기법은 이러한 문제의 특정 측면을 보완하려고 하지만, 자체적인 가정과 매개변수 선택을 필요로 한다.

살리언시 맵은 모델의 아키텍처와 구현 세부 사항에도 영향을 받을 수 있다. 서로 다른 활성화 함수, 정규화 계층(Normalization Layers), 잔차 연결(Residual Connections), 전처리 파이프라인(Preprocessing Pipelines)은 기울기 전파(Gradient Propagation)에 영향을 미칠 수 있다. 따라서 서로 다른 아키텍처에서 생성된 살리언시 맵을 비교할 때는 계산 구조와 실험 설정을 함께 고려해야 한다.

또 다른 한계는 상관관계(Correlation)와 인과관계(Causation)의 차이에 있다. 강한 기울기를 가진 영역은 예측과 연관되어 있을 수 있지만, 이것이 해당 영역이 예측에 인과적으로 필요한 특징(Causally Necessary Feature)이라는 사실을 증명하지는 않는다. 인과적 관련성을 보다 직접적으로 조사하기 위해 연구자는 살리언시 분석을 가림 실험(Occlusion Experiments), 반사실적 이미지 수정(Counterfactual Image Modifications), 통제된 입력 개입(Controlled Input Interventions)과 결합할 수 있다. 이러한 보완적 방법은 강조된 영역을 변경했을 때 실제로 모델의 동작이 달라지는지 판단하는 데 도움을 준다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 살리언시 맵은 변화하는 환경 조건에서 인식 네트워크가 사용하는 시각 정보를 조사하는 데 도움을 줄 수 있다. 이동 로봇(Mobile Robot)은 그림자, 반사 표면, 움직이는 객체, 부분적인 가림, 익숙하지 않은 환경을 마주할 수 있다. 이러한 조건에서 기여도 패턴을 비교하면 인식 시스템이 관련 객체와 환경 구조에 일관되게 집중하는지 확인할 수 있다. 이러한 분석은 인식 정보가 추적, 계획, 제어 모듈로 전달되기 전에 보다 신뢰할 수 있는 인식 시스템을 구축하는 데 기여할 수 있다.

생산 시스템(Production Systems)에서는 살리언시 분석을 보다 광범위한 모니터링 및 평가 작업 흐름(Monitoring and Evaluation Workflow)에 통합해야 한다. 엔지니어는 대표 샘플, 어려운 사례, 예상하지 못한 예측, 새로운 운영 조건에서 수집된 샘플에 대한 설명을 주기적으로 조사할 수 있다. 기여도 패턴의 변화는 데이터 드리프트(Data Drift), 이미지 획득 조건의 변화, 새로운 모델 취약점에 대한 단서를 제공할 수 있다. 그러나 기여도 변화는 모델 실패의 독립적인 증거로 취급하기보다는 예측 지표와 실제 운영 결과를 함께 고려하여 조사해야 한다.

궁극적으로 살리언시 맵은 수치적인 모델 예측과 입력 이미지에 포함된 시각 정보 사이의 중요한 연결고리를 제공한다. 입력 기울기를 계산하고, 평활화 전략(Smoothing Strategies)을 적용하며, 참조 경로를 따라 기울기를 통합하고, 다양한 조건에서 기여도 패턴을 비교함으로써 연구자는 CNN의 예측이 개별 이미지 영역에 어떻게 의존하는지 조사할 수 있다. 필터 시각화(Filter Visualization), 특징 맵 분석(Feature Map Analysis), Grad-CAM, 가림 민감도(Occlusion Sensitivity), 정량적 검증(Quantitative Validation)과 결합할 때 살리언시 기법은 더욱 이해하기 쉽고 신뢰할 수 있는 컴퓨터 비전 시스템을 개발하기 위한 가치 있는 도구가 된다.

## 12.03 Grad CAM and Grad CAM PlusPlus [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Gradient-weighted Class Activation Mapping (Grad-CAM) is a widely used visual explanation technique for understanding how convolutional neural networks (CNNs) arrive at particular predictions. It identifies image regions that contribute to a selected class prediction by combining gradient information with convolutional feature maps. Unlike basic saliency methods that calculate gradients directly with respect to input pixels, Grad-CAM operates on intermediate convolutional representations, allowing it to produce class-specific localization maps that are easier to associate with meaningful visual structures.

The central motivation behind Grad-CAM is to make deep neural network predictions more understandable without requiring changes to the original model architecture or retraining. CNNs learn hierarchical visual representations through multiple convolutional layers, but their internal decision processes are difficult to inspect directly. Grad-CAM provides a mechanism for identifying which spatial regions in an input image are associated with a particular prediction, helping researchers investigate whether a model focuses on relevant objects, object parts, or potentially misleading background information.

Grad-CAM combines two important sources of information. Convolutional feature maps preserve spatial information about the input image, while gradients indicate how strongly each feature map influences a selected class score. By combining these two signals, Grad-CAM estimates the importance of different spatial locations for a target prediction. The resulting heatmap highlights regions that contribute positively to the selected class score rather than simply showing where visual patterns are detected.

Let a trained CNN receive an input image \\\\(X\\\\) and produce a score \\\\(y\^c\\\\) for a target class \\\\(c\\\\). Consider the feature maps generated by a selected convolutional layer, represented as \\\\(A\^k\\\\), where \\\\(k\\\\) identifies a particular channel. Grad-CAM calculates the gradients of the target class score with respect to these feature maps. These gradients describe how changes in the spatial activations of each channel influence the selected class score.

The gradients are then globally averaged across the spatial dimensions of each feature map to obtain channel importance weights. The importance weight for channel \\\\(k\\\\) can be expressed as \\\\(\\alpha_k\^c\\\\). This weight summarizes the overall influence of the corresponding feature map on the target class prediction. A channel with a larger positive importance weight contributes more strongly to the selected class score within the local gradient approximation.

The Grad-CAM localization map is calculated by combining the feature maps with their corresponding importance weights. The weighted feature maps are summed across channels, and a ReLU activation is applied to retain positive contributions. The resulting expression is commonly written as \\\\(L\\_{\\mathrm{Grad-CAM}}\^c = \\mathrm{ReLU}\\left(\\sum_k \\alpha_k\^c A\^k\\right)\\\\). This operation produces a coarse spatial heatmap representing regions that positively support the selected class prediction.

The application of ReLU is an important design choice in Grad-CAM. The objective is generally to identify image regions that provide positive evidence for a target class rather than regions that suppress its score. Negative contributions are therefore removed from the final localization map. This makes the resulting visualization easier to interpret as a map of supporting evidence, although it does not represent every factor involved in the model\'s decision.

The localization map is typically smaller than the original input image because convolutional feature maps often have reduced spatial resolution. To display the result together with the original image, the heatmap is resized using interpolation and overlaid on the input. Color intensity represents the relative strength of the activation, allowing researchers to identify image regions associated with the selected class. The overlay is a visualization of approximate spatial relevance rather than an exact object segmentation.

The choice of convolutional layer strongly influences Grad-CAM results. Earlier layers preserve detailed spatial information but generally represent simple visual patterns such as edges and textures. Deeper layers contain more semantic information associated with objects and object parts, but their spatial resolution is usually lower. For many classification networks, the final convolutional layer provides a useful balance between semantic relevance and spatial localization.

Selecting an inappropriate target layer can produce misleading visualizations. If the selected layer is too early, the heatmap may emphasize low-level structures without clearly identifying the object responsible for the prediction. If the layer is too deep and has very limited spatial resolution, the resulting map may be excessively coarse. Researchers should therefore examine multiple candidate layers and select one appropriate for the architecture and interpretation objective.

One of the major advantages of Grad-CAM is its compatibility with different CNN architectures. It can be applied to classification networks such as VGG, ResNet, DenseNet, and EfficientNet without changing their learned weights. The same principle can also be adapted to many object detection and segmentation architectures by selecting an appropriate target output and convolutional feature representation. This flexibility makes Grad-CAM useful for comparing model behavior across different network designs.

Grad-CAM is particularly valuable for investigating whether a classification model recognizes the intended object rather than relying on unrelated visual context. For example, a model trained to identify animals may produce a correct prediction while focusing primarily on the surrounding environment. A Grad-CAM heatmap can reveal whether the model\'s positive evidence is concentrated around the animal or distributed across irrelevant background regions. This helps expose shortcut learning and dataset bias.

In industrial inspection, Grad-CAM can help engineers investigate whether a CNN identifies actual product defects. When a model predicts a surface defect, the heatmap can be compared with the annotated defect region to determine whether the network focuses on the relevant abnormality. If the strongest activation appears around product edges, manufacturing fixtures, printed labels, or lighting artifacts, the model may be using unintended correlations. Such findings can guide dataset improvement and model refinement.

In medical imaging, Grad-CAM provides an additional perspective on the anatomical regions associated with a classification result. Researchers can compare highlighted regions with expert annotations and clinically relevant structures. However, a heatmap that overlaps with a plausible anatomical region does not establish that the model has learned a clinically valid diagnostic mechanism. Grad-CAM should therefore support clinical investigation rather than replace expert interpretation or independent medical validation.

Grad-CAM can also be extended beyond conventional image classification. In object detection, the target score may correspond to a particular predicted class, bounding box, or detection instance. The explanation must be calculated with respect to a clearly defined output because detectors generate multiple predictions simultaneously. Selecting an appropriate detection allows researchers to investigate which image regions contribute to the classification or confidence of that specific object.

For semantic segmentation, Grad-CAM can be adapted to investigate the evidence associated with a selected class or spatial region. Instead of using a single classification score, researchers may aggregate segmentation logits over selected pixels or examine the output associated with a particular location. This allows the visualization to reveal which input regions influence segmentation decisions, including incorrect boundaries and confusion between similar categories.

Although Grad-CAM is effective, its original formulation has limitations when multiple instances of the same class appear in an image. Global average pooling of gradients produces a single importance weight for each feature map. This process summarizes the channel\'s overall contribution but may not fully capture different spatial contributions associated with individual object instances. Consequently, multiple objects may be represented by a combined or incomplete activation region.

Grad-CAM++ was introduced to improve localization quality, particularly in images containing multiple instances of the same category. It extends the original Grad-CAM formulation by using higher-order gradient information to calculate more detailed importance weights. Instead of relying only on globally averaged first-order gradients, Grad-CAM++ incorporates spatially dependent weighting factors that better represent the contribution of different locations within a feature map.

The central idea of Grad-CAM++ is to calculate a more refined importance coefficient for each spatial location and feature channel. These coefficients are derived from higher-order derivatives of the target class score with respect to feature map activations. By considering how gradient values vary across spatial positions, Grad-CAM++ can distinguish regions that contribute differently to the same class prediction. This can improve the localization of multiple objects or multiple relevant object parts.

In Grad-CAM++, the channel importance weight is calculated using a combination of spatially dependent coefficients and positive first-order gradients. The resulting weights are aggregated across spatial locations and used to combine the corresponding feature maps. A ReLU operation is then applied to generate the final class-specific localization map. This approach provides a more detailed weighting mechanism than the single global gradient average used in standard Grad-CAM.

The use of higher-order gradients makes Grad-CAM++ mathematically more involved than the original method. Its implementation requires careful handling of gradient calculations and numerical stability. Depending on the model architecture and automatic differentiation framework, calculating higher-order derivatives may increase computational cost and memory requirements. These considerations are important when analyzing large CNNs or processing large image datasets.

Grad-CAM and Grad-CAM++ share the same general objective, but their weighting mechanisms produce different localization characteristics. Standard Grad-CAM provides a relatively simple and computationally efficient approximation of class-specific spatial relevance. Grad-CAM++ introduces more detailed spatial weighting and can produce improved localization in certain multi-instance scenarios. However, the newer method does not guarantee better explanations for every architecture, dataset, or prediction task.

A practical implementation of Grad-CAM begins by loading a trained CNN and selecting a target convolutional layer. The model is placed in evaluation mode, and an input image is processed using the same preprocessing pipeline used during normal inference. A forward pass is performed while capturing the selected layer\'s feature maps. The corresponding gradients are then calculated with respect to a selected target class score.

In PyTorch, forward hooks can capture the activation tensor from the target convolutional layer, while backward hooks or direct gradient-retention mechanisms can capture the corresponding gradients. The target class score is selected from the model output, and backward propagation calculates its gradients. These activations and gradients are then used to calculate channel importance weights and construct the Grad-CAM heatmap.

A robust implementation should ensure that the captured activations and gradients correspond to the same forward pass. Gradient accumulation from previous operations should be avoided, and the model should not be placed inside a context that disables automatic differentiation. The selected target layer must also produce spatial feature maps rather than only a flattened vector, because Grad-CAM relies on spatial information to construct its localization map.

In TensorFlow and Keras, Grad-CAM can be implemented using \`tf.GradientTape\`. An intermediate model can return both the target convolutional feature maps and the final prediction scores. During the forward computation, the gradient tape records the relationship between the target feature maps and the selected class score. The gradients are then calculated and spatially averaged to obtain the channel weights required for the localization map.

The final heatmap requires several postprocessing operations. The localization map is typically normalized to a convenient intensity range, resized to the original image dimensions, and combined with the original image using a color map. Normalization helps improve visual readability, but it also changes the apparent relative intensity between different examples. When comparing explanations across images or models, researchers should preserve the original heatmap values and use consistent visualization settings.

Target selection is especially important when the model produces multiple outputs. In a classification network, the target can be the predicted class or a specific class chosen for investigation. In a detector, the target may be a particular detection score. In segmentation, the target may be the aggregated score of a class over a selected spatial region. A poorly defined target can cause the resulting heatmap to represent an unintended combination of model outputs.

Grad-CAM visualizations should also be evaluated through controlled experiments rather than accepted solely because they appear meaningful. Researchers can compare heatmaps with ground-truth object regions, defect annotations, segmentation masks, or expert-defined regions of interest. Quantitative localization measures such as intersection over union (IoU) can provide additional evidence about spatial agreement, although they do not independently establish explanation faithfulness.

One useful validation approach is occlusion testing. Researchers can cover regions highlighted by Grad-CAM and observe whether the target class score decreases. The same experiment can be performed on regions with weak activation to compare their influence. If removing highly highlighted regions consistently produces stronger prediction changes than removing less relevant regions, this provides additional evidence that the heatmap captures meaningful predictive information. However, occlusion can introduce artificial visual patterns and should be interpreted carefully.

Another important consideration is that Grad-CAM visualizations are class-discriminative but relatively coarse. The method identifies regions associated with a selected class, not necessarily the exact boundaries of the object. A highlighted region may include surrounding pixels, overlapping objects, or contextual information. For precise object localization, Grad-CAM should be combined with object detection, segmentation, or other localization techniques rather than treated as a replacement for them.

Grad-CAM and Grad-CAM++ also have limitations related to gradient saturation, model architecture, and feature map resolution. If gradients become small, the resulting importance weights may not adequately represent relevant contributions. If the selected convolutional layer has low spatial resolution, the heatmap may lose fine details. These limitations should be considered when selecting target layers and interpreting visual explanations.

In robotics and Physical AI systems, Grad-CAM can help investigate the visual evidence used by perception networks in operational environments. A robot may need to recognize objects under changing illumination, partial occlusion, motion blur, reflective surfaces, or unfamiliar backgrounds. Class-specific heatmaps can help determine whether the network focuses on relevant objects and environmental structures. This analysis is particularly useful when perception outputs influence downstream tracking, planning, navigation, and manipulation modules.

For production computer vision systems, Grad-CAM can become part of a broader debugging and monitoring workflow. Engineers can generate explanations for representative samples, incorrect predictions, low-confidence outputs, and newly collected operational images. Comparing these heatmaps over time may reveal changes in the regions used by the model, potentially indicating data drift or changes in acquisition conditions. Such findings should be interpreted alongside accuracy metrics, error analysis, and operational performance measurements.

Ultimately, Grad-CAM and Grad-CAM++ provide practical methods for connecting CNN predictions with spatial regions in their input images. Grad-CAM uses gradient-based channel importance weights to identify positive class-related evidence, while Grad-CAM++ introduces more refined spatial weighting through higher-order gradient information. When combined with saliency maps, feature map visualization, occlusion sensitivity, and quantitative validation, these techniques provide a stronger foundation for understanding CNN behavior and developing reliable, interpretable computer vision systems.

기울기 가중 클래스 활성화 매핑(Gradient-weighted Class Activation Mapping, Grad-CAM)은 합성곱 신경망(Convolutional Neural Networks, CNNs)이 특정 예측에 도달하는 방식을 이해하기 위해 널리 사용되는 시각적 설명 기법(Visual Explanation Technique)이다. 이 기법은 기울기 정보(Gradient Information)와 합성곱 특징 맵(Convolutional Feature Maps)을 결합하여 선택된 클래스의 예측에 기여하는 이미지 영역을 식별한다. 입력 픽셀에 대한 기울기를 직접 계산하는 기본적인 살리언시 기법(Basic Saliency Methods)과 달리, Grad-CAM은 중간 합성곱 표현(Intermediate Convolutional Representations)을 사용한다. 이를 통해 의미 있는 시각적 구조와 연관 짓기 쉬운 클래스별 위치 맵(Class-Specific Localization Maps)을 생성할 수 있다.

Grad-CAM의 핵심적인 목적은 원래 모델 아키텍처를 변경하거나 재학습하지 않고도 심층 신경망의 예측을 보다 쉽게 이해할 수 있도록 하는 것이다. CNN은 여러 합성곱 계층을 통해 계층적인 시각 표현(Hierarchical Visual Representations)을 학습하지만, 내부 의사결정 과정(Internal Decision Processes)을 직접 조사하는 것은 어렵다. Grad-CAM은 입력 이미지에서 특정 예측과 연관된 공간적 영역(Spatial Regions)을 식별하는 메커니즘을 제공한다. 이를 통해 연구자는 모델이 관련 객체, 객체의 일부 또는 오해를 유발할 수 있는 배경 정보에 집중하는지 조사할 수 있다.

Grad-CAM은 두 가지 중요한 정보원을 결합한다. 합성곱 특징 맵은 입력 이미지에 대한 공간 정보를 유지하고, 기울기는 각 특징 맵이 선택된 클래스 점수에 얼마나 강하게 영향을 미치는지 나타낸다. Grad-CAM은 이 두 가지 신호를 결합하여 대상 예측에 대한 서로 다른 공간적 위치의 중요도를 추정한다. 그 결과 생성되는 히트맵(Heatmap)은 단순히 시각적 패턴이 감지된 위치를 보여주는 것이 아니라, 선택된 클래스 점수에 긍정적으로 기여하는 영역을 강조한다.

학습된 CNN에 입력 이미지 \\\\(X\\\\)가 주어지고, 대상 클래스 \\\\(c\\\\)에 대한 점수 \\\\(y\^c\\\\)가 생성된다고 가정하자. 선택된 합성곱 계층에서 생성되는 특징 맵을 \\\\(A\^k\\\\)로 표현하며, 여기서 \\\\(k\\\\)는 특정 채널을 나타낸다. Grad-CAM은 이러한 특징 맵에 대한 대상 클래스 점수의 기울기를 계산한다. 이 기울기는 각 채널의 공간적 활성화값이 변화할 때 선택된 클래스 점수가 어떻게 영향을 받는지 설명한다.

이후 기울기는 각 특징 맵의 공간적 차원 전체에 걸쳐 전역 평균화(Global Average Pooling)되어 채널 중요도 가중치(Channel Importance Weights)를 계산한다. 채널 \\\\(k\\\\)에 대한 중요도 가중치는 \\\\(\\alpha_k\^c\\\\)로 표현할 수 있다. 이 가중치는 해당 특징 맵이 대상 클래스 예측에 미치는 전반적인 영향을 요약한다. 더 큰 양의 중요도 가중치를 가진 채널은 국소 기울기 근사(Local Gradient Approximation) 관점에서 선택된 클래스 점수에 더 강하게 기여한다.

Grad-CAM 위치 추정 맵(Grad-CAM Localization Map)은 특징 맵과 이에 대응하는 중요도 가중치를 결합하여 계산한다. 가중치가 적용된 특징 맵을 채널 전체에 걸쳐 합산하고, 양의 기여도를 유지하기 위해 ReLU 활성화 함수를 적용한다. 일반적으로 이 연산은 \\\\(L\\_{\\mathrm{Grad-CAM}}\^c = \\mathrm{ReLU}\\left(\\sum_k \\alpha_k\^c A\^k\\right)\\\\)로 표현된다. 이 연산은 선택된 클래스 예측을 긍정적으로 뒷받침하는 영역을 나타내는 거친 공간적 히트맵(Coarse Spatial Heatmap)을 생성한다.

ReLU의 적용은 Grad-CAM에서 중요한 설계 선택이다. 일반적인 목적은 대상 클래스 점수를 억제하는 영역보다는 해당 점수에 긍정적인 증거를 제공하는 이미지 영역을 식별하는 것이다. 따라서 음의 기여도(Negative Contributions)는 최종 위치 추정 맵에서 제거된다. 이러한 처리 방식은 결과 시각화를 예측을 뒷받침하는 증거 맵으로 이해하기 쉽게 만든다. 다만 모델의 의사결정에 관여하는 모든 요소를 표현하는 것은 아니다.

위치 추정 맵은 합성곱 특징 맵의 공간 해상도가 감소하는 경우가 많기 때문에 일반적으로 원본 입력 이미지보다 작은 크기를 가진다. 원본 이미지와 함께 결과를 표시하기 위해 보간법(Interpolation)을 사용하여 히트맵의 크기를 조정한 다음 입력 이미지 위에 중첩한다. 색상 강도(Color Intensity)는 활성화의 상대적인 크기를 나타내며, 이를 통해 연구자는 선택된 클래스와 연관된 이미지 영역을 식별할 수 있다. 이러한 중첩 이미지는 정확한 객체 분할(Object Segmentation)이 아니라 근사적인 공간적 관련성(Approximate Spatial Relevance)을 시각화한 것이다.

합성곱 계층의 선택은 Grad-CAM 결과에 큰 영향을 미친다. 초기 계층은 에지와 텍스처 같은 단순한 시각 패턴을 표현하지만, 상세한 공간 정보를 보존한다. 심층 계층은 객체 및 객체의 일부와 관련된 의미론적 정보를 포함하지만 공간 해상도는 일반적으로 더 낮다. 많은 이미지 분류 네트워크에서는 마지막 합성곱 계층이 의미론적 관련성과 공간적 위치 추정 사이에서 유용한 균형을 제공한다.

적절하지 않은 대상 계층(Target Layer)을 선택하면 오해를 유발하는 시각화가 생성될 수 있다. 선택한 계층이 너무 초기 단계에 있으면 히트맵이 예측을 유발한 객체를 명확하게 식별하지 못하고 저수준 구조(Low-Level Structures)를 강조할 수 있다. 반대로 계층이 너무 깊고 공간 해상도가 매우 낮으면 결과 맵이 지나치게 거칠어질 수 있다. 따라서 연구자는 여러 후보 계층을 조사하고 네트워크 아키텍처와 해석 목적에 적합한 계층을 선택해야 한다.

Grad-CAM의 주요 장점 중 하나는 다양한 CNN 아키텍처와 호환된다는 점이다. VGG, ResNet, DenseNet, EfficientNet과 같은 분류 네트워크에 학습된 가중치를 변경하지 않고 적용할 수 있다. 동일한 원리는 적절한 대상 출력과 합성곱 특징 표현을 선택함으로써 다양한 객체 탐지 및 분할 아키텍처에도 적용할 수 있다. 이러한 유연성은 서로 다른 네트워크 설계에서 모델의 동작을 비교하는 데 Grad-CAM을 유용하게 만든다.

Grad-CAM은 분류 모델이 관련 없는 시각적 맥락에 의존하는 대신 의도한 객체를 실제로 인식하는지 조사하는 데 특히 유용하다. 예를 들어, 동물을 식별하도록 학습된 모델이 정확한 예측을 생성하면서도 주변 환경에 주로 집중할 수 있다. Grad-CAM 히트맵은 모델의 긍정적인 증거가 동물 주변에 집중되어 있는지, 아니면 관련 없는 배경 영역 전체에 분산되어 있는지 보여줄 수 있다. 이를 통해 지름길 학습(Shortcut Learning)과 데이터셋 편향(Dataset Bias)을 발견하는 데 도움을 얻을 수 있다.

산업 검사(Industrial Inspection)에서 Grad-CAM은 CNN이 실제 제품 결함을 식별하는지 엔지니어가 조사할 수 있도록 지원한다. 모델이 표면 결함을 예측할 때 히트맵을 어노테이션된 결함 영역과 비교하여 네트워크가 관련된 이상 현상에 집중하는지 확인할 수 있다. 가장 강한 활성화가 제품 가장자리, 제조 고정 장치(Manufacturing Fixtures), 인쇄된 라벨, 조명 아티팩트(Lighting Artifacts) 주변에 나타난다면 모델이 의도하지 않은 상관관계를 활용하고 있을 가능성이 있다. 이러한 결과는 데이터셋 개선과 모델 정교화(Model Refinement)의 방향을 설정하는 데 도움을 준다.

의료 영상(Medical Imaging)에서 Grad-CAM은 분류 결과와 연관된 해부학적 영역(Anatomical Regions)을 추가적인 관점에서 조사할 수 있도록 한다. 연구자는 강조된 영역을 전문가의 어노테이션 및 임상적으로 관련된 구조와 비교할 수 있다. 그러나 히트맵이 타당해 보이는 해부학적 영역과 겹친다고 해서 모델이 임상적으로 유효한 진단 메커니즘을 학습했다는 사실이 입증되는 것은 아니다. 따라서 Grad-CAM은 전문가의 해석이나 독립적인 의료 검증을 대체하는 것이 아니라 임상적 조사를 지원하는 도구로 사용해야 한다.

Grad-CAM은 기존 이미지 분류를 넘어 다양한 작업으로 확장할 수 있다. 객체 탐지(Object Detection)에서는 대상 점수가 특정 예측 클래스, 경계 상자 또는 탐지 인스턴스(Detection Instance)에 대응할 수 있다. 탐지 모델은 동시에 여러 예측을 생성하므로 명확하게 정의된 출력을 기준으로 설명을 계산해야 한다. 적절한 탐지 결과를 선택하면 연구자는 특정 객체의 분류 점수나 신뢰도에 어떤 이미지 영역이 기여하는지 조사할 수 있다.

의미론적 분할(Semantic Segmentation)에서는 특정 클래스 또는 공간 영역과 연관된 증거를 조사하도록 Grad-CAM을 조정할 수 있다. 단일 분류 점수를 사용하는 대신 선택된 픽셀에 대한 분할 로짓(Segmentation Logits)을 집계하거나 특정 위치와 관련된 출력을 조사할 수 있다. 이를 통해 시각화는 잘못된 경계나 유사한 범주 사이의 혼동을 포함하여 분할 결정에 영향을 미치는 입력 영역을 보여줄 수 있다.

Grad-CAM은 효과적인 방법이지만 이미지에 동일한 클래스의 여러 객체 인스턴스가 존재하는 경우 원래의 공식에 몇 가지 한계가 있다. 기울기의 전역 평균화(Global Average Pooling)는 각 특징 맵에 대해 하나의 중요도 가중치를 생성한다. 이 과정은 해당 채널의 전체적인 기여도를 요약하지만, 개별 객체 인스턴스와 연관된 서로 다른 공간적 기여도를 충분히 포착하지 못할 수 있다. 그 결과 여러 객체가 하나로 결합되거나 불완전한 활성화 영역으로 표현될 수 있다.

Grad-CAM++는 동일한 범주에 속하는 여러 인스턴스가 포함된 이미지에서 위치 추정 품질을 개선하기 위해 도입되었다. 이 방법은 더 세밀한 중요도 가중치를 계산하기 위해 고차 기울기 정보(Higher-Order Gradient Information)를 사용하는 방식으로 기존 Grad-CAM 공식을 확장한다. 1차 기울기의 전역 평균에만 의존하는 대신 공간적으로 종속적인 가중 계수(Spatially Dependent Weighting Factors)를 활용하여 특징 맵 내부의 서로 다른 위치가 기여하는 정도를 더 정확하게 표현한다.

Grad-CAM++의 핵심 개념은 각 공간적 위치와 특징 채널에 대해 보다 정교한 중요도 계수(Importance Coefficients)를 계산하는 것이다. 이러한 계수는 대상 클래스 점수를 특징 맵 활성화값에 대해 미분한 고차 도함수(Higher-Order Derivatives)를 통해 도출된다. 기울기 값이 공간적 위치에 따라 어떻게 달라지는지 고려함으로써 Grad-CAM++는 동일한 클래스 예측에 서로 다르게 기여하는 영역을 구분할 수 있다. 이를 통해 여러 객체 또는 관련된 여러 객체 부분의 위치를 더 정확하게 추정할 수 있다.

Grad-CAM++에서는 공간적으로 종속된 계수와 양의 1차 기울기를 결합하여 채널 중요도 가중치를 계산한다. 이렇게 생성된 가중치는 공간적 위치 전체에 걸쳐 집계되고, 해당 특징 맵을 결합하는 데 사용된다. 이후 ReLU 연산을 적용하여 최종 클래스별 위치 추정 맵을 생성한다. 이러한 접근 방식은 표준 Grad-CAM에서 사용하는 단일 전역 기울기 평균보다 더 세밀한 가중치 메커니즘을 제공한다.

고차 기울기를 사용하기 때문에 Grad-CAM++는 원래 방법보다 수학적으로 더 복잡하다. 구현 과정에서는 기울기 계산과 수치적 안정성(Numerical Stability)을 신중하게 처리해야 한다. 모델 아키텍처와 자동 미분 프레임워크(Automatic Differentiation Framework)에 따라 고차 도함수를 계산하는 데 더 많은 연산 비용과 메모리 요구량이 발생할 수 있다. 이러한 요소는 대규모 CNN을 분석하거나 대량의 이미지 데이터셋을 처리할 때 중요하게 고려해야 한다.

Grad-CAM과 Grad-CAM++는 동일한 일반적인 목적을 공유하지만 가중치 계산 메커니즘에 따라 서로 다른 위치 추정 특성을 나타낸다. 표준 Grad-CAM은 클래스별 공간적 관련성을 비교적 단순하고 계산 효율적인 방식으로 근사한다. Grad-CAM++는 더 세밀한 공간적 가중치를 도입하여 특정한 다중 객체 인스턴스 상황에서 위치 추정 성능을 개선할 수 있다. 그러나 새로운 방법이 모든 아키텍처, 데이터셋, 예측 작업에서 항상 더 나은 설명을 보장하는 것은 아니다.

Grad-CAM의 실제 구현은 학습된 CNN을 불러오고 대상 합성곱 계층을 선택하는 것에서 시작한다. 모델을 평가 모드(Evaluation Mode)로 설정하고 일반적인 추론에 사용되는 것과 동일한 전처리 파이프라인을 통해 입력 이미지를 처리한다. 선택된 계층의 특징 맵을 수집하면서 순전파를 수행한다. 이후 선택된 대상 클래스 점수에 대한 기울기를 계산한다.

PyTorch에서는 순전파 훅(Forward Hooks)을 사용하여 대상 합성곱 계층의 활성화 텐서(Activation Tensor)를 수집할 수 있으며, 역전파 훅(Backward Hooks) 또는 직접적인 기울기 보존 메커니즘(Gradient-Retention Mechanisms)을 사용하여 대응하는 기울기를 수집할 수 있다. 모델 출력에서 대상 클래스 점수를 선택하고 역전파를 수행하여 해당 기울기를 계산한다. 이후 이러한 활성화값과 기울기를 사용하여 채널 중요도 가중치를 계산하고 Grad-CAM 히트맵을 생성한다.

안정적인 구현을 위해서는 수집된 활성화값과 기울기가 동일한 순전파 과정에 대응하는지 확인해야 한다. 이전 연산에서 발생한 기울기가 누적되지 않도록 주의해야 하며, 자동 미분을 비활성화하는 실행 환경 안에서 모델을 실행해서는 안 된다. 또한 선택된 대상 계층은 평탄화된 벡터(Flattened Vector)가 아니라 공간적 특징 맵을 생성해야 한다. Grad-CAM은 위치 추정 맵을 구성하기 위해 공간 정보에 의존하기 때문이다.

TensorFlow와 Keras에서는 \`tf.GradientTape\`를 사용하여 Grad-CAM을 구현할 수 있다. 중간 모델(Intermediate Model)을 구성하여 대상 합성곱 특징 맵과 최종 예측 점수를 함께 반환하도록 만들 수 있다. 순전파 계산 중 기울기 테이프(Gradient Tape)는 대상 특징 맵과 선택된 클래스 점수 사이의 관계를 기록한다. 이후 기울기를 계산하고 공간적 평균화를 수행하여 위치 추정 맵에 필요한 채널 가중치를 얻는다.

최종 히트맵을 생성하려면 여러 후처리 연산(Postprocessing Operations)이 필요하다. 일반적으로 위치 추정 맵을 적절한 강도 범위로 정규화하고, 원본 이미지 크기로 조정한 다음 색상 맵(Color Map)을 사용하여 원본 이미지와 결합한다. 정규화는 시각적 가독성을 높이는 데 도움을 주지만 서로 다른 예제 사이의 상대적인 강도 표현을 변화시킨다. 이미지나 모델 간 설명을 비교할 때는 원본 히트맵 값을 보존하고 일관된 시각화 설정을 사용해야 한다.

모델이 여러 출력을 생성하는 경우 대상 선택은 특히 중요하다. 분류 네트워크에서는 예측된 클래스 또는 조사 대상으로 지정한 특정 클래스를 선택할 수 있다. 탐지 모델에서는 특정 탐지 점수가 대상이 될 수 있다. 분할 모델에서는 선택된 공간 영역에 대한 클래스 점수의 집계값을 사용할 수 있다. 대상이 적절하게 정의되지 않으면 결과 히트맵은 의도하지 않은 여러 모델 출력의 조합을 나타낼 수 있다.

Grad-CAM 시각화는 단순히 의미 있어 보인다는 이유만으로 받아들이기보다는 통제된 실험(Controlled Experiments)을 통해 평가해야 한다. 연구자는 히트맵을 정답 객체 영역(Ground-Truth Object Regions), 결함 어노테이션(Defect Annotations), 분할 마스크(Segmentation Masks), 전문가가 정의한 관심 영역(Regions of Interest)과 비교할 수 있다. 교집합 대비 합집합(Intersection over Union, IoU)과 같은 정량적 위치 추정 지표(Quantitative Localization Measures)는 공간적 일치 정도에 대한 추가적인 근거를 제공할 수 있다. 다만 이러한 지표만으로 설명의 충실도(Explanation Faithfulness)가 독립적으로 입증되는 것은 아니다.

유용한 검증 방법 중 하나는 가림 테스트(Occlusion Testing)이다. 연구자는 Grad-CAM이 강조한 영역을 가리고 대상 클래스 점수가 감소하는지 관찰할 수 있다. 동일한 실험을 활성화가 약한 영역에서도 수행하여 그 영향을 비교할 수 있다. 강하게 강조된 영역을 제거했을 때 관련성이 낮은 영역을 제거하는 경우보다 예측 점수가 일관되게 더 크게 변화한다면, 히트맵이 의미 있는 예측 정보를 포착한다는 추가적인 근거가 될 수 있다. 그러나 가림 연산은 인위적인 시각 패턴을 유발할 수 있으므로 결과를 신중하게 해석해야 한다.

또 다른 중요한 고려 사항은 Grad-CAM 시각화가 클래스 판별적(Class-Discriminative)이지만 공간적으로는 상대적으로 거칠다는 점이다. 이 방법은 선택된 클래스와 연관된 영역을 식별하지만 객체의 정확한 경계를 반드시 나타내는 것은 아니다. 강조된 영역에는 주변 픽셀, 중첩된 객체, 맥락 정보가 포함될 수 있다. 정밀한 객체 위치 추정(Object Localization)을 위해서는 Grad-CAM을 객체 탐지, 분할 또는 기타 위치 추정 기법과 결합해야 하며, 이러한 방법을 대체하는 수단으로 취급해서는 안 된다.

Grad-CAM과 Grad-CAM++는 기울기 포화(Gradient Saturation), 모델 아키텍처, 특징 맵 해상도와 관련된 한계도 가지고 있다. 기울기가 매우 작아지면 결과 중요도 가중치가 관련 기여도를 충분히 표현하지 못할 수 있다. 선택된 합성곱 계층의 공간 해상도가 낮으면 히트맵에서 세부 정보가 손실될 수 있다. 이러한 한계를 고려하여 대상 계층을 선택하고 시각적 설명을 해석해야 한다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 Grad-CAM은 운영 환경에서 인식 네트워크가 사용하는 시각적 증거를 조사하는 데 도움을 줄 수 있다. 로봇은 변화하는 조명, 부분적인 가림, 모션 블러(Motion Blur), 반사 표면, 익숙하지 않은 배경에서도 객체를 인식해야 할 수 있다. 클래스별 히트맵(Class-Specific Heatmaps)은 네트워크가 관련 객체와 환경 구조에 집중하는지 확인하는 데 도움을 준다. 이러한 분석은 인식 결과가 후속 추적, 계획, 내비게이션, 조작 모듈에 영향을 미치는 상황에서 특히 유용하다.

생산 환경의 컴퓨터 비전 시스템(Production Computer Vision Systems)에서는 Grad-CAM을 보다 광범위한 디버깅 및 모니터링 작업 흐름(Debugging and Monitoring Workflow)의 일부로 활용할 수 있다. 엔지니어는 대표 샘플, 잘못된 예측, 낮은 신뢰도 출력, 새롭게 수집된 운영 이미지에 대한 설명을 생성할 수 있다. 시간의 흐름에 따라 이러한 히트맵을 비교하면 모델이 활용하는 이미지 영역의 변화를 발견할 수 있으며, 이는 데이터 드리프트(Data Drift)나 이미지 획득 조건의 변화를 나타내는 단서가 될 수 있다. 이러한 결과는 정확도 지표, 오류 분석(Error Analysis), 운영 성능 측정값과 함께 해석해야 한다.

궁극적으로 Grad-CAM과 Grad-CAM++는 CNN의 예측을 입력 이미지의 공간적 영역과 연결하는 실용적인 방법을 제공한다. Grad-CAM은 기울기 기반 채널 중요도 가중치를 사용하여 클래스와 관련된 긍정적인 증거를 식별하며, Grad-CAM++는 고차 기울기 정보를 통한 보다 정교한 공간적 가중치를 도입한다. 이러한 기법을 살리언시 맵(Saliency Maps), 특징 맵 시각화(Feature Map Visualization), 가림 민감도(Occlusion Sensitivity), 정량적 검증(Quantitative Validation)과 결합하면 CNN의 동작을 이해하고 신뢰할 수 있으며 해석 가능한 컴퓨터 비전 시스템을 개발하기 위한 더욱 견고한 기반을 마련할 수 있다.

## 12.04 Occlusion Sensitivity [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Occlusion sensitivity is an important model interpretability technique used to investigate how different regions of an input image influence the predictions of convolutional neural networks (CNNs). Instead of examining internal network parameters or calculating gradients, this method systematically modifies selected regions of an input image and observes how the model output changes. By measuring the effect of removing or replacing visual information, researchers can identify image regions that contribute significantly to a particular prediction.

The fundamental idea behind occlusion sensitivity is that a model should respond differently when important visual information is removed from its input. If a CNN recognizes an object based on its characteristic visual features, covering an important part of that object may reduce the corresponding class prediction score. Conversely, covering an irrelevant background region may produce little change. Comparing these responses provides a practical way to investigate which image regions influence the model\'s behavior.

Unlike gradient-based interpretability methods such as saliency maps and Grad-CAM, occlusion sensitivity does not require calculating derivatives through the network. It uses repeated forward inference with modified input images. This makes the technique conceptually straightforward and applicable to many model architectures, including networks that do not provide convenient access to intermediate gradients. Its primary requirement is the ability to evaluate the model on multiple input variations.

The method begins with an original input image and a selected prediction target. The target may be the predicted class, a specific class chosen by the researcher, or a particular output score in a more complex model. A small region of the image is then covered or replaced with another value. The modified image is passed through the CNN, and the resulting target score is compared with the score obtained from the original image.

If the target score decreases significantly after a region is occluded, the removed region may contain visual information that supports the selected prediction. If the score remains relatively unchanged, the region may have limited influence under the current experimental conditions. If the score increases after occlusion, the removed region may have contained information that suppressed the target prediction or introduced conflicting visual evidence.

The resulting sensitivity values can be organized into an occlusion map. Each value represents the change in the target prediction score associated with modifying a particular image region. These values are assigned to the corresponding spatial locations and converted into a two-dimensional representation. The resulting map provides a visual summary of how different image regions influence the selected model output.

A basic mathematical formulation can represent the original target score as \\\\(S_c(X)\\\\), where \\\\(X\\\\) is the input image and \\\\(c\\\\) is the selected class. Let \\\\(X\\_{i,j}\^{occ}\\\\) represent the image after occluding a region centered at spatial position \\\\((i,j)\\\\). The occlusion sensitivity at that position can be calculated as \\\\(O\\_{i,j}\^{c}=S_c(X)-S_c(X\\_{i,j}\^{occ})\\\\). A positive value indicates that occlusion decreases the target score, while a negative value indicates that occlusion increases it.

The interpretation of occlusion sensitivity depends on the prediction score being measured. Researchers may use a class probability, a pre-softmax logit, a detection confidence score, or another model output. These choices can produce different sensitivity patterns because probability normalization and interactions between competing classes affect the measured values. For many classification analyses, using the target class logit can provide a more direct measure of changes in the model\'s class-specific evidence.

The size of the occlusion region is one of the most important parameters in this method. A small occlusion window provides relatively fine spatial resolution and can identify localized regions of influence. However, very small windows may fail to capture larger visual structures because important features are often distributed across neighboring pixels. A larger window can reveal broader object-level dependencies but may obscure which specific parts of an object are responsible for the prediction.

The stride used to move the occlusion window across the image also affects the resulting map. A small stride produces more overlapping evaluations and generally provides a denser sensitivity representation. A larger stride reduces computational requirements but may miss narrow or localized regions of importance. The selection of window size and stride should therefore reflect the image resolution, object dimensions, expected feature scale, and available computational resources.

The replacement value used to cover an image region is another critical design decision. A common approach is to replace the selected region with a constant value, such as black, gray, or the dataset mean. This creates a simple artificial occlusion that removes much of the original visual information. However, the replacement value can itself introduce visual patterns that influence the network\'s prediction.

Using a constant black region may be appropriate for certain normalized image representations, but it may produce an unrealistic input for models trained on natural images. A gray region or dataset mean may reduce some visual discontinuities, although it does not guarantee that the modified image remains within the original training distribution. Therefore, replacement strategies should be selected according to the preprocessing pipeline and the visual characteristics of the target domain.

Blur-based occlusion provides an alternative to constant replacement. Instead of inserting a uniform patch, the selected region is blurred to reduce high-frequency visual information while preserving its approximate color and spatial structure. This approach can reduce the artificial boundaries introduced by constant masking. Nevertheless, blurring changes image characteristics and may affect the model in ways unrelated to the removal of a particular semantic feature.

Another approach uses inpainting or contextual replacement to fill the occluded region with visually plausible content. Inpainting methods attempt to reconstruct missing image information from surrounding pixels or learned generative models. This can produce more realistic modified images, but it introduces additional assumptions about what the missing region should contain. The reconstructed content may preserve some information that the original model would otherwise use, making the interpretation more complex.

Sliding-window occlusion is the most common implementation strategy. A fixed-size window is moved across the image according to a predefined stride. At each position, the selected region is replaced, and the modified image is evaluated by the model. Repeating this process across the entire image produces a collection of prediction scores that can be converted into a spatial sensitivity map.

The computational cost of sliding-window occlusion depends on the image dimensions, window size, stride, and number of prediction targets. If an image requires hundreds or thousands of window evaluations, the method may become significantly slower than gradient-based alternatives. For large datasets or high-resolution images, researchers may need to reduce the evaluation density, use batch inference, or limit analysis to selected regions.

Batch processing can improve computational efficiency by evaluating multiple occluded images in a single inference operation. Instead of processing each modified image independently, the implementation generates a batch containing several occlusion variations. The CNN then processes these images together, allowing GPU parallelism to reduce execution overhead. However, memory requirements increase with batch size, so an appropriate balance between throughput and available GPU memory is necessary.

In PyTorch, occlusion sensitivity can be implemented by creating copies of the original input tensor and modifying selected spatial regions. Each modified image is passed through the model, and the target score is extracted from the output. The difference between the original and modified scores is recorded at the corresponding window location. These values are then accumulated into a two-dimensional map, with appropriate handling of overlapping regions.

In TensorFlow and Keras, the same process can be implemented using tensor slicing and batch prediction. The original image is processed first to obtain the reference score. Modified image batches are then generated by replacing selected regions, and the model evaluates their predictions. The resulting score differences are mapped back to their corresponding spatial positions to construct the final occlusion sensitivity representation.

The construction of the final occlusion map requires careful treatment of overlapping windows. When multiple occlusion windows cover the same pixel, their sensitivity values may be averaged or combined using another aggregation strategy. Averaging provides a smoother representation and reduces the influence of individual window positions. The final map is often normalized and resized to match the original image dimensions for visualization.

Normalization should be applied carefully because it changes the apparent magnitude of sensitivity values. Independently normalizing each map can make weak responses appear as strong as important responses, which may be misleading when comparing different images or classes. Researchers should preserve the original score differences and distinguish between relative visualization intensity and the actual numerical effect of occlusion.

Occlusion sensitivity is particularly useful for identifying whether a CNN relies on object regions or contextual information. In image classification, a model may correctly recognize a vehicle but depend heavily on the road, background buildings, or surrounding environment. By covering different regions, researchers can investigate whether removing the vehicle itself causes a greater score reduction than removing its surroundings. This provides evidence about the visual information used by the classifier.

In industrial inspection, occlusion sensitivity can help determine whether defect classification models focus on actual abnormalities. Consider a system designed to detect scratches, cracks, surface contamination, or deformation. Researchers can cover the annotated defect region and compare the resulting prediction score with the original score. If the score decreases substantially, the defect region may contain important predictive information. If the score remains stable, the model may be relying on other visual characteristics.

This analysis is also useful for identifying dataset shortcuts. An industrial model may associate a particular product background, camera position, fixture, or lighting condition with a defect category. Occlusion experiments can reveal whether removing these contextual regions changes the prediction more strongly than removing the actual defect. Such findings can motivate improved dataset balancing, additional environmental variation, and more representative training examples.

In medical imaging, occlusion sensitivity can be used to investigate which anatomical regions influence a classification prediction. Researchers may systematically cover selected regions and examine changes in the probability or logit associated with a target condition. These results can be compared with expert annotations and known anatomical structures. However, artificial occlusion may create unrealistic medical images, so the resulting maps should be treated as exploratory evidence rather than clinical explanations.

For object detection, occlusion sensitivity requires selecting an appropriate detection target. A detector may produce several bounding boxes and class scores for different objects. Researchers can investigate the confidence of a specific detection while occluding different image regions. This helps determine whether the selected object prediction depends on the object itself, neighboring objects, or contextual background information.

In semantic segmentation, occlusion sensitivity can be calculated using the score associated with a selected class or region of interest. By covering different parts of the input image, researchers can observe how segmentation scores change at specific output locations or across an entire class region. This is useful for investigating segmentation boundary errors, missing objects, and confusion between visually similar categories.

Occlusion sensitivity can also be extended to video-based CNN systems. Instead of covering spatial regions in a single image, researchers can modify selected spatial areas across multiple frames or temporarily remove information from particular time intervals. The resulting prediction changes can reveal which visual regions and temporal segments contribute to a video classification or recognition result. For temporal models, maintaining consistent modifications across frames is important to avoid introducing artificial motion patterns.

One of the major advantages of occlusion sensitivity is its model-agnostic nature. The technique does not depend on a specific network architecture or internal gradient representation. It can be applied to CNNs, transformer-based vision models, and other systems that provide prediction outputs for modified inputs. This makes it useful for comparative interpretability studies across different model families.

Another advantage is its intuitive relationship with controlled intervention. Rather than inferring importance exclusively from mathematical derivatives, occlusion sensitivity directly modifies the input and measures the resulting prediction change. This provides an experimentally grounded way to investigate model behavior. However, the intervention remains artificial, and the resulting score difference should not automatically be interpreted as proof of causal importance.

A fundamental limitation is that occlusion can create out-of-distribution inputs. CNNs are generally trained on images with particular statistical properties. Replacing a region with a uniform patch, blur, or artificial content may generate an image that differs significantly from the training distribution. The model\'s response may therefore reflect its sensitivity to the artificial occlusion pattern rather than the semantic importance of the removed information.

Another limitation is that the method measures the effect of removing information rather than the complete contribution of that information. A region may contain useful visual evidence, but the network may also recognize the same object through redundant features elsewhere in the image. Removing one region may produce only a small score change even when that region contains meaningful information. This means that low occlusion sensitivity does not necessarily indicate that a region is irrelevant.

The relationship between occlusion size and semantic meaning also requires careful consideration. A small patch may remove only part of an edge or texture, while a larger patch may eliminate an entire object component and surrounding context simultaneously. Consequently, different window sizes can produce different explanations for the same prediction. Multi-scale occlusion analysis can help reveal whether a model depends on fine details, object parts, or broader contextual structures.

Overlapping features introduce additional complexity. CNNs often learn distributed representations in which several channels and spatial regions contribute jointly to a prediction. A feature may be represented redundantly across different image regions or through multiple visual patterns. Occlusion sensitivity evaluates local input modifications, but it may not fully capture these distributed interactions. Therefore, the resulting map should be considered an approximation of regional influence.

Occlusion sensitivity should be compared with other interpretability methods to obtain a more comprehensive understanding of model behavior. Saliency maps estimate local input sensitivity through gradients, while Grad-CAM identifies class-specific spatial relevance through convolutional feature maps. Occlusion sensitivity measures prediction changes after direct input modification. When these methods highlight similar regions, confidence in the consistency of the explanation may increase. When their results differ, the disagreement can reveal important properties of the model or the explanation methods themselves.

Quantitative evaluation can strengthen occlusion-based analysis. Researchers can compare high-sensitivity regions with ground-truth object masks, defect annotations, or expert-defined regions of interest. Metrics such as intersection over union, precision, recall, and localization accuracy can provide additional measurements of spatial agreement. However, these metrics evaluate localization consistency rather than fully establishing that the explanation reflects the model\'s internal reasoning.

Deletion and insertion tests provide related evaluation strategies. In a deletion test, image regions are progressively removed according to their estimated importance, and the target prediction score is monitored. A meaningful importance ranking should generally produce a faster decrease in the target score when highly influential regions are removed first. In an insertion test, regions are progressively restored to a reference image, and the increase in the target score is measured.

These tests can help compare different explanation methods under a common evaluation protocol. For example, a Grad-CAM map, saliency map, and occlusion map can each be used to rank image regions. Their deletion and insertion curves can then be compared to investigate which method produces a more useful ranking of influential regions. Nevertheless, the choice of reference image, replacement strategy, and evaluation metric can affect the results.

In robotics and Physical AI systems, occlusion sensitivity can support the analysis of perception reliability under real-world operating conditions. A mobile robot may encounter partial object occlusion, shadows, reflective surfaces, motion blur, and complex backgrounds. Engineers can systematically modify these regions and examine whether important object predictions remain stable. This helps identify whether perception models rely on robust object characteristics or fragile contextual information.

For autonomous navigation and manipulation, occlusion analysis can also investigate how perception networks respond to the removal of critical environmental information. Covering a road boundary, obstacle region, object grasping area, or navigation landmark may reveal the relative influence of these visual elements on a prediction. Such experiments can support the investigation of perception weaknesses before they propagate into downstream planning and control systems.

In production computer vision systems, occlusion sensitivity can be integrated into model debugging, validation, and monitoring workflows. Engineers can apply the method to representative images, incorrect predictions, difficult samples, and data collected under changing operational conditions. Repeated analysis may reveal changes in the image regions that influence predictions, providing clues about data drift, environmental variation, or unexpected model dependencies.

Ultimately, occlusion sensitivity provides a direct experimental approach to understanding how different image regions influence CNN predictions. By systematically covering or replacing selected input regions and measuring the resulting changes in model outputs, researchers can identify influential visual information, investigate contextual dependencies, and detect potential shortcut learning. Although computationally expensive and sensitive to the choice of occlusion strategy, the method provides a valuable complement to gradient-based interpretability techniques and contributes to the development of more reliable, transparent, and trustworthy computer vision systems.

가림 민감도(Occlusion Sensitivity)는 입력 이미지의 서로 다른 영역이 합성곱 신경망(Convolutional Neural Networks, CNNs)의 예측에 어떤 영향을 미치는지 조사하기 위해 사용되는 중요한 모델 해석 가능성(Model Interpretability) 기법이다. 이 방법은 네트워크 내부 매개변수를 조사하거나 기울기를 계산하는 대신, 입력 이미지에서 선택된 영역을 체계적으로 수정하고 모델 출력이 어떻게 변화하는지 관찰한다. 시각 정보를 제거하거나 대체했을 때 발생하는 영향을 측정함으로써 연구자는 특정 예측에 크게 기여하는 이미지 영역을 식별할 수 있다.

가림 민감도의 기본 개념은 입력에서 중요한 시각 정보가 제거되었을 때 모델이 이에 따라 다르게 반응해야 한다는 것이다. CNN이 객체의 특징적인 시각적 특성을 기반으로 객체를 인식한다면, 해당 객체의 중요한 부분을 가렸을 때 관련 클래스의 예측 점수가 감소할 수 있다. 반대로 관련성이 낮은 배경 영역을 가리면 변화가 거의 발생하지 않을 수 있다. 이러한 반응을 비교하면 어떤 이미지 영역이 모델의 동작에 영향을 미치는지 실질적으로 조사할 수 있다.

살리언시 맵(Saliency Maps)이나 Grad-CAM과 같은 기울기 기반 해석 가능성 기법(Gradient-Based Interpretability Methods)과 달리, 가림 민감도는 네트워크를 통한 미분값을 계산할 필요가 없다. 수정된 입력 이미지를 사용하여 반복적으로 순전파 추론(Forward Inference)을 수행한다. 따라서 개념적으로 이해하기 쉽고, 중간 기울기 정보에 접근하기 어려운 네트워크를 포함한 다양한 모델 아키텍처에 적용할 수 있다. 주요 요구 사항은 여러 입력 변형에 대해 모델을 평가할 수 있어야 한다는 것이다.

이 방법은 원본 입력 이미지와 선택된 예측 대상을 지정하는 것에서 시작한다. 대상은 모델이 예측한 클래스, 연구자가 선택한 특정 클래스 또는 복잡한 모델의 특정 출력 점수가 될 수 있다. 이후 이미지의 작은 영역을 가리거나 다른 값으로 대체한다. 수정된 이미지를 CNN에 입력하고, 그 결과로 생성된 대상 점수를 원본 이미지에서 얻은 점수와 비교한다.

특정 영역을 가린 후 대상 점수가 크게 감소한다면, 제거된 영역에 선택된 예측을 뒷받침하는 시각 정보가 포함되어 있을 가능성이 있다. 점수가 거의 변하지 않는다면 현재 실험 조건에서 해당 영역의 영향력이 제한적일 수 있다. 가림 이후 점수가 증가한다면 제거된 영역이 대상 예측을 억제하는 정보를 포함했거나 서로 충돌하는 시각적 증거를 제공했을 가능성이 있다.

이렇게 계산된 민감도 값은 가림 맵(Occlusion Map)으로 구성할 수 있다. 각 값은 특정 이미지 영역을 수정했을 때 대상 예측 점수가 얼마나 변화하는지를 나타낸다. 이러한 값은 해당 공간적 위치에 할당되어 2차원 표현으로 변환된다. 최종적으로 생성된 맵은 서로 다른 이미지 영역이 선택된 모델 출력에 어떤 영향을 미치는지 시각적으로 요약한다.

기본적인 수학적 표현에서 원본 대상 점수를 \\\\(S_c(X)\\\\)로 나타낼 수 있다. 여기서 \\\\(X\\\\)는 입력 이미지이고 \\\\(c\\\\)는 선택된 클래스이다. 공간적 위치 \\\\((i,j)\\\\)를 중심으로 특정 영역을 가린 이미지를 \\\\(X\\_{i,j}\^{occ}\\\\)로 표현하자. 해당 위치의 가림 민감도는 \\\\(O\\_{i,j}\^{c}=S_c(X)-S_c(X\\_{i,j}\^{occ})\\\\)로 계산할 수 있다. 양수 값은 가림으로 인해 대상 점수가 감소했음을 의미하며, 음수 값은 가림으로 인해 대상 점수가 증가했음을 나타낸다.

가림 민감도의 해석은 어떤 예측 점수를 측정하는지에 따라 달라진다. 연구자는 클래스 확률(Class Probability), 소프트맥스 이전 로짓(Pre-Softmax Logit), 탐지 신뢰도 점수(Detection Confidence Score) 또는 다른 모델 출력을 사용할 수 있다. 확률 정규화(Probability Normalization)와 경쟁 클래스 간의 상호작용이 측정값에 영향을 미치기 때문에 이러한 선택에 따라 서로 다른 민감도 패턴이 생성될 수 있다. 많은 분류 분석에서는 대상 클래스 로짓(Target Class Logit)을 사용하면 모델의 클래스별 증거 변화를 보다 직접적으로 측정할 수 있다.

가림 영역의 크기는 이 방법에서 가장 중요한 매개변수 중 하나이다. 작은 가림 윈도우(Occlusion Window)는 비교적 높은 공간 해상도를 제공하며 국소적인 영향 영역을 식별할 수 있다. 그러나 매우 작은 윈도우는 중요한 특징이 인접한 여러 픽셀에 분산되어 있을 수 있기 때문에 더 큰 시각적 구조를 충분히 포착하지 못할 수 있다. 큰 윈도우는 객체 수준의 광범위한 의존성을 보여줄 수 있지만, 객체의 어떤 부분이 예측에 책임이 있는지 구체적으로 구분하기 어려워질 수 있다.

가림 윈도우를 이미지 전체에 이동시키는 스트라이드(Stride) 역시 결과 맵에 영향을 미친다. 작은 스트라이드를 사용하면 더 많은 영역이 서로 중첩되어 평가되므로 일반적으로 더 조밀한 민감도 표현을 얻을 수 있다. 큰 스트라이드는 계산 요구량을 줄이지만 폭이 좁거나 국소적인 중요 영역을 놓칠 수 있다. 따라서 윈도우 크기와 스트라이드는 이미지 해상도, 객체 크기, 예상되는 특징의 규모, 사용 가능한 계산 자원을 고려하여 선택해야 한다.

이미지 영역을 가릴 때 사용하는 대체값(Replacement Value)도 중요한 설계 요소이다. 일반적인 방법은 선택된 영역을 검은색, 회색 또는 데이터셋 평균값과 같은 일정한 값으로 대체하는 것이다. 이러한 방식은 원래의 시각 정보를 대부분 제거하는 단순한 인위적 가림을 생성한다. 그러나 대체값 자체가 네트워크의 예측에 영향을 미치는 새로운 시각적 패턴을 만들어낼 수 있다.

일정한 검은색 영역으로 대체하는 방식은 특정 정규화 이미지 표현(Normalized Image Representations)에 적합할 수 있지만, 자연 이미지로 학습된 모델에서는 비현실적인 입력을 생성할 수 있다. 회색 영역이나 데이터셋 평균값을 사용하면 일부 시각적 불연속성(Visual Discontinuities)을 줄일 수 있지만, 수정된 이미지가 원래의 학습 데이터 분포(Training Data Distribution)에 포함된다는 보장은 없다. 따라서 대체 전략은 전처리 파이프라인과 대상 도메인의 시각적 특성에 따라 선택해야 한다.

블러 기반 가림(Blur-Based Occlusion)은 일정한 값으로 대체하는 방식의 대안이다. 균일한 패치를 삽입하는 대신 선택된 영역을 흐리게 만들어 대략적인 색상과 공간 구조를 유지하면서 고주파 시각 정보(High-Frequency Visual Information)를 감소시킨다. 이 접근 방식은 일정한 마스킹으로 발생하는 인위적인 경계를 줄일 수 있다. 그러나 블러 처리 역시 이미지의 특성을 변화시키므로 특정 의미론적 특징(Semantic Feature)의 제거와 직접 관련되지 않은 방식으로 모델에 영향을 줄 수 있다.

또 다른 접근 방식은 인페인팅(Inpainting)이나 문맥 기반 대체(Contextual Replacement)를 사용하여 가려진 영역을 시각적으로 자연스러운 콘텐츠로 채우는 것이다. 인페인팅 방법은 주변 픽셀이나 학습된 생성 모델(Learned Generative Models)을 사용하여 누락된 이미지 정보를 복원하려고 한다. 이를 통해 보다 현실적인 수정 이미지를 생성할 수 있지만, 누락된 영역에 어떤 콘텐츠가 존재해야 하는지에 대한 추가적인 가정을 도입한다. 복원된 콘텐츠가 원래 모델이 활용하던 일부 정보를 유지할 수 있으므로 해석이 더 복잡해질 수 있다.

슬라이딩 윈도우 가림(Sliding-Window Occlusion)은 가장 일반적인 구현 전략이다. 고정된 크기의 윈도우를 미리 정의된 스트라이드에 따라 이미지 전체에 이동시킨다. 각 위치에서 선택된 영역을 대체하고 수정된 이미지를 모델에 입력한다. 이 과정을 이미지 전체에 반복하면 여러 예측 점수가 수집되며, 이를 공간적 민감도 맵으로 변환할 수 있다.

슬라이딩 윈도우 가림의 계산 비용은 이미지 크기, 윈도우 크기, 스트라이드, 예측 대상의 수에 따라 달라진다. 이미지 하나를 평가하는 데 수백 또는 수천 번의 윈도우 추론이 필요하다면 기울기 기반 대안보다 훨씬 느려질 수 있다. 대규모 데이터셋이나 고해상도 이미지에서는 평가 밀도를 낮추거나 배치 추론(Batch Inference)을 사용하거나 선택된 영역만 분석해야 할 수 있다.

배치 처리는 여러 개의 가려진 이미지를 하나의 추론 연산에서 평가함으로써 계산 효율성을 향상시킬 수 있다. 수정된 이미지를 각각 독립적으로 처리하는 대신 여러 가림 변형을 포함하는 배치를 생성한다. 이후 CNN이 이 이미지들을 동시에 처리하여 GPU 병렬 처리(GPU Parallelism)를 통해 실행 오버헤드(Execution Overhead)를 줄일 수 있다. 그러나 배치 크기가 커지면 메모리 요구량도 증가하므로 처리량과 사용 가능한 GPU 메모리 사이에서 적절한 균형을 유지해야 한다.

PyTorch에서는 원본 입력 텐서의 복사본을 생성하고 선택된 공간 영역을 수정하여 가림 민감도를 구현할 수 있다. 수정된 각 이미지를 모델에 전달하고 대상 점수를 출력에서 추출한다. 원본 점수와 수정된 점수의 차이를 계산하여 해당 윈도우 위치에 기록한다. 이후 이 값들을 2차원 맵에 누적하며, 서로 중첩되는 영역을 적절하게 처리한다.

TensorFlow와 Keras에서는 텐서 슬라이싱(Tensor Slicing)과 배치 예측(Batch Prediction)을 사용하여 동일한 과정을 구현할 수 있다. 먼저 원본 이미지를 처리하여 기준 점수를 얻는다. 이후 선택된 영역을 대체하여 수정된 이미지 배치를 생성하고 모델이 각 이미지의 예측을 수행한다. 최종적으로 점수 차이를 해당 공간적 위치에 다시 매핑하여 가림 민감도 표현을 구성한다.

최종 가림 맵을 생성할 때는 서로 중첩되는 윈도우를 신중하게 처리해야 한다. 여러 가림 윈도우가 동일한 픽셀을 포함하는 경우 해당 민감도 값들을 평균하거나 다른 집계 전략을 사용하여 결합할 수 있다. 평균화는 더 부드러운 표현을 제공하고 개별 윈도우 위치의 영향력을 줄인다. 최종 맵은 일반적으로 시각화를 위해 정규화하고 원본 이미지 크기에 맞게 조정한다.

정규화는 민감도 값의 겉으로 보이는 크기를 변화시키기 때문에 신중하게 적용해야 한다. 각 맵을 독립적으로 정규화하면 약한 반응도 중요한 반응만큼 강하게 보일 수 있으며, 이는 서로 다른 이미지나 클래스를 비교할 때 오해를 유발할 수 있다. 연구자는 원래의 점수 차이를 보존하고 상대적인 시각화 강도와 실제 수치적 영향을 구분해야 한다.

가림 민감도는 CNN이 객체 영역과 문맥 정보(Contextual Information) 중 어느 쪽에 의존하는지 식별하는 데 특히 유용하다. 이미지 분류에서 모델은 차량을 정확하게 인식하면서도 도로, 배경 건물 또는 주변 환경에 크게 의존할 수 있다. 서로 다른 영역을 가림으로써 연구자는 차량 자체를 제거했을 때 주변 환경을 제거한 경우보다 더 큰 점수 감소가 발생하는지 조사할 수 있다. 이는 분류 모델이 실제로 어떤 시각 정보를 활용하는지 판단하기 위한 근거를 제공한다.

산업 검사에서 가림 민감도는 결함 분류 모델이 실제 이상 현상에 집중하는지 판단하는 데 도움을 줄 수 있다. 긁힘, 균열, 표면 오염, 변형을 탐지하도록 설계된 시스템을 생각해 보자. 연구자는 어노테이션된 결함 영역을 가리고 원본 점수와 수정된 예측 점수를 비교할 수 있다. 점수가 크게 감소한다면 결함 영역에 중요한 예측 정보가 포함되어 있을 가능성이 있다. 점수가 안정적으로 유지된다면 모델이 다른 시각적 특성에 의존하고 있을 수 있다.

이러한 분석은 데이터셋 지름길(Dataset Shortcuts)을 식별하는 데도 유용하다. 산업용 모델은 특정 제품 배경, 카메라 위치, 고정 장치 또는 조명 조건을 결함 범주와 연결하여 학습할 수 있다. 가림 실험을 통해 이러한 문맥적 영역을 제거했을 때 실제 결함을 제거한 경우보다 예측이 더 크게 변화하는지 확인할 수 있다. 이러한 결과는 데이터셋 균형 개선, 환경적 다양성 확대, 보다 대표성 있는 학습 샘플 확보의 필요성을 제시할 수 있다.

의료 영상(Medical Imaging)에서 가림 민감도는 특정 해부학적 영역이 분류 예측에 어떤 영향을 미치는지 조사하는 데 활용할 수 있다. 연구자는 선택된 영역을 체계적으로 가리고 특정 질환과 연관된 확률이나 로짓의 변화를 확인할 수 있다. 이러한 결과는 전문가의 어노테이션 및 알려진 해부학적 구조와 비교할 수 있다. 그러나 인위적인 가림은 비현실적인 의료 이미지를 생성할 수 있으므로 결과 맵은 임상적 설명이 아니라 탐색적 근거로 취급해야 한다.

객체 탐지(Object Detection)에서는 적절한 탐지 대상을 선택해야 한다. 탐지 모델은 여러 객체에 대해 다수의 경계 상자와 클래스 점수를 생성할 수 있다. 연구자는 서로 다른 이미지 영역을 가리면서 특정 탐지 결과의 신뢰도를 조사할 수 있다. 이를 통해 선택된 객체의 예측이 객체 자체, 인접한 객체 또는 문맥적 배경 정보에 의존하는지 판단할 수 있다.

의미론적 분할(Semantic Segmentation)에서는 선택된 클래스 또는 관심 영역(Region of Interest)과 연관된 점수를 사용하여 가림 민감도를 계산할 수 있다. 입력 이미지의 서로 다른 부분을 가리면서 특정 출력 위치 또는 클래스 영역 전체에서 분할 점수가 어떻게 변화하는지 관찰할 수 있다. 이는 분할 경계 오류(Segmentation Boundary Errors), 객체 누락, 시각적으로 유사한 범주 간의 혼동을 조사하는 데 유용하다.

가림 민감도는 비디오 기반 CNN 시스템(Video-Based CNN Systems)으로도 확장할 수 있다. 단일 이미지의 공간 영역을 가리는 대신 여러 프레임에 걸쳐 특정 공간 영역을 수정하거나 특정 시간 구간의 정보를 일시적으로 제거할 수 있다. 이렇게 생성된 예측 변화는 비디오 분류 또는 인식 결과에 어떤 시각적 영역과 시간적 구간(Temporal Segments)이 기여하는지 보여줄 수 있다. 시간적 모델에서는 인위적인 움직임 패턴이 발생하지 않도록 프레임 전체에 걸쳐 일관된 수정을 유지하는 것이 중요하다.

가림 민감도의 주요 장점 중 하나는 모델 독립성(Model-Agnostic Nature)이다. 이 기법은 특정 네트워크 아키텍처나 내부 기울기 표현에 의존하지 않는다. 수정된 입력에 대한 예측 출력을 제공하는 CNN, 트랜스포머 기반 비전 모델(Transformer-Based Vision Models), 기타 시스템에 적용할 수 있다. 이러한 특성은 서로 다른 모델 계열 간의 비교 해석 가능성 연구(Comparative Interpretability Studies)에 유용하다.

또 다른 장점은 통제된 개입(Controlled Intervention)과 직관적인 관계를 가진다는 점이다. 가림 민감도는 수학적 미분값만으로 중요성을 추론하는 대신 입력을 직접 수정하고 그에 따른 예측 변화를 측정한다. 이를 통해 모델의 동작을 조사하기 위한 실험적 근거를 확보할 수 있다. 그러나 이러한 개입은 여전히 인위적인 조작이며, 결과로 나타난 점수 차이를 인과적 중요성(Causal Importance)의 증거로 자동 해석해서는 안 된다.

근본적인 한계 중 하나는 가림으로 인해 분포 외 입력(Out-of-Distribution Inputs)이 생성될 수 있다는 것이다. CNN은 일반적으로 특정한 통계적 특성을 가진 이미지로 학습된다. 이미지의 일부를 균일한 패치, 블러 또는 인위적인 콘텐츠로 대체하면 학습 데이터 분포와 상당히 다른 이미지가 생성될 수 있다. 따라서 모델의 반응은 제거된 정보의 의미론적 중요성보다 인위적인 가림 패턴에 대한 민감도를 반영할 수 있다.

또 다른 한계는 이 방법이 정보의 전체적인 기여도를 측정하는 것이 아니라 해당 정보를 제거했을 때 발생하는 영향을 측정한다는 점이다. 특정 영역에 유용한 시각적 증거가 포함되어 있더라도 네트워크는 이미지의 다른 위치에 존재하는 중복 특징(Redundant Features)을 통해 동일한 객체를 인식할 수 있다. 하나의 영역을 제거하더라도 점수 변화가 작을 수 있으며, 이는 해당 영역에 의미 있는 정보가 없다는 뜻은 아니다. 따라서 낮은 가림 민감도가 해당 영역의 무관성을 반드시 의미하지는 않는다.

가림 크기와 의미론적 의미 사이의 관계도 신중하게 고려해야 한다. 작은 패치는 에지나 텍스처의 일부만 제거할 수 있지만, 큰 패치는 객체의 전체 구성 요소와 주변 문맥을 동시에 제거할 수 있다. 그 결과 동일한 예측에 대해서도 서로 다른 윈도우 크기가 서로 다른 설명을 생성할 수 있다. 다중 스케일 가림 분석(Multi-Scale Occlusion Analysis)은 모델이 세부적인 시각 정보, 객체의 부분 또는 더 넓은 문맥 구조에 의존하는지 파악하는 데 도움을 줄 수 있다.

중첩된 특징(Overlapping Features)은 추가적인 복잡성을 유발한다. CNN은 여러 채널과 공간 영역이 함께 예측에 기여하는 분산 표현(Distributed Representations)을 학습하는 경우가 많다. 하나의 특징은 이미지의 여러 영역에 중복되어 표현되거나 여러 시각적 패턴을 통해 나타날 수 있다. 가림 민감도는 국소적인 입력 수정의 영향을 평가하지만 이러한 분산된 상호작용을 완전히 포착하지 못할 수 있다. 따라서 결과 맵은 영역별 영향력에 대한 근사치로 이해해야 한다.

모델 동작을 보다 종합적으로 이해하기 위해서는 가림 민감도를 다른 해석 가능성 기법과 비교해야 한다. 살리언시 맵은 기울기를 통해 국소적인 입력 민감도를 추정하며, Grad-CAM은 합성곱 특징 맵을 통해 클래스별 공간적 관련성을 식별한다. 가림 민감도는 입력을 직접 수정한 후 예측 변화량을 측정한다. 이러한 방법들이 유사한 영역을 강조한다면 설명의 일관성에 대한 신뢰가 높아질 수 있다. 결과가 서로 다르다면 그 차이를 통해 모델이나 설명 기법 자체의 중요한 특성을 발견할 수 있다.

정량적 평가는 가림 기반 분석을 더욱 강화할 수 있다. 연구자는 높은 민감도를 보이는 영역을 정답 객체 마스크(Ground-Truth Object Masks), 결함 어노테이션, 전문가가 정의한 관심 영역과 비교할 수 있다. 교집합 대비 합집합(Intersection over Union, IoU), 정밀도(Precision), 재현율(Recall), 위치 추정 정확도(Localization Accuracy)와 같은 지표는 공간적 일치 정도를 추가로 측정할 수 있다. 그러나 이러한 지표는 위치 추정의 일관성을 평가하는 것이며, 설명이 모델의 내부 추론을 완전히 반영한다는 사실을 입증하지는 않는다.

삭제 테스트(Deletion Test)와 삽입 테스트(Insertion Test)는 관련된 평가 전략을 제공한다. 삭제 테스트에서는 중요도가 높다고 추정된 이미지 영역을 순차적으로 제거하고 대상 예측 점수를 관찰한다. 의미 있는 중요도 순위라면 영향력이 높은 영역을 먼저 제거할수록 일반적으로 대상 점수가 더 빠르게 감소해야 한다. 삽입 테스트에서는 기준 이미지(Reference Image)에 이미지 영역을 순차적으로 복원하면서 대상 점수가 얼마나 증가하는지 측정한다.

이러한 테스트는 공통된 평가 프로토콜(Common Evaluation Protocol)에서 서로 다른 설명 방법을 비교하는 데 도움을 줄 수 있다. 예를 들어 Grad-CAM 맵, 살리언시 맵, 가림 맵을 각각 사용하여 이미지 영역의 순위를 정할 수 있다. 이후 삭제 및 삽입 곡선(Deletion and Insertion Curves)을 비교하여 어떤 방법이 영향력 있는 영역을 더 유용하게 순위화하는지 조사할 수 있다. 그러나 기준 이미지, 대체 전략, 평가 지표의 선택에 따라 결과가 달라질 수 있다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 가림 민감도는 실제 운영 조건에서 인식 신뢰성(Perception Reliability)을 분석하는 데 도움을 줄 수 있다. 이동 로봇은 부분적인 객체 가림, 그림자, 반사 표면, 모션 블러, 복잡한 배경을 마주할 수 있다. 엔지니어는 이러한 영역을 체계적으로 수정하고 중요한 객체 예측이 안정적으로 유지되는지 조사할 수 있다. 이를 통해 인식 모델이 강건한 객체 특성에 의존하는지 아니면 취약한 문맥 정보에 의존하는지 식별할 수 있다.

자율주행(Autonomous Navigation)과 조작(Manipulation) 분야에서도 가림 분석을 통해 중요한 환경 정보가 제거되었을 때 인식 네트워크가 어떻게 반응하는지 조사할 수 있다. 도로 경계, 장애물 영역, 객체 파지 영역(Object Grasping Area), 내비게이션 랜드마크(Navigation Landmark)를 가리면 이러한 시각 요소가 예측에 미치는 상대적인 영향을 확인할 수 있다. 이러한 실험은 인식상의 약점이 후속 계획 및 제어 시스템으로 전파되기 전에 문제를 조사하는 데 도움을 준다.

생산 환경의 컴퓨터 비전 시스템(Production Computer Vision Systems)에서는 가림 민감도를 모델 디버깅, 검증, 모니터링 작업 흐름에 통합할 수 있다. 엔지니어는 대표 이미지, 잘못된 예측, 어려운 샘플, 운영 조건이 변화하는 환경에서 수집된 데이터에 이 방법을 적용할 수 있다. 반복적인 분석은 예측에 영향을 미치는 이미지 영역의 변화를 발견할 수 있으며, 이를 통해 데이터 드리프트, 환경 변화, 예상하지 못한 모델 의존성에 대한 단서를 얻을 수 있다.

궁극적으로 가림 민감도는 서로 다른 이미지 영역이 CNN의 예측에 어떤 영향을 미치는지 이해하기 위한 직접적인 실험적 접근 방식을 제공한다. 선택된 입력 영역을 체계적으로 가리거나 대체하고 모델 출력의 변화를 측정함으로써 연구자는 영향력 있는 시각 정보를 식별하고, 문맥적 의존성을 조사하며, 잠재적인 지름길 학습을 발견할 수 있다. 계산 비용이 높고 가림 전략의 선택에 민감하다는 한계가 있지만, 이 방법은 기울기 기반 해석 가능성 기법을 보완하는 가치 있는 수단이며, 보다 신뢰할 수 있고 투명하며 믿을 수 있는 컴퓨터 비전 시스템을 개발하는 데 기여한다.

## 12.05 Embedding Visualization tSNE UMAP [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Embedding visualization is an important technique for understanding how convolutional neural networks (CNNs) organize and represent visual information in their internal feature spaces. During training, CNNs transform raw input images into numerical feature vectors that encode visual characteristics such as edges, textures, shapes, object parts, and semantic patterns. These representations are often high-dimensional and cannot be directly inspected through ordinary visualization methods. Embedding visualization addresses this challenge by projecting high-dimensional feature representations into two-dimensional or three-dimensional spaces.

The central objective of embedding visualization is to investigate the geometric organization of learned feature representations. Images that share similar visual characteristics may produce feature vectors that are close to one another in the embedding space, while visually or semantically different images may be positioned farther apart. By examining these relationships, researchers can investigate whether a CNN has learned meaningful visual structures and whether its internal representations distinguish different classes effectively.

An embedding is a numerical representation of an input sample generated by a neural network. In a CNN, embeddings are typically extracted from an intermediate convolutional layer, a global pooling layer, or the feature layer immediately before the final classification head. For example, a CNN may transform an image into a feature vector containing hundreds or thousands of numerical values. Each dimension captures some aspect of the learned representation, although individual dimensions do not necessarily correspond to directly interpretable visual concepts.

The embedding space provides a mathematical representation of similarities among input samples. Images with related patterns may have similar activation structures and therefore occupy nearby positions under an appropriate distance metric. Common similarity measures include Euclidean distance and cosine similarity. Euclidean distance measures the geometric distance between feature vectors, whereas cosine similarity measures the angular relationship between their directions. The choice of metric can influence how relationships are interpreted.

High-dimensional embeddings provide substantial representational capacity, but their complexity makes direct visualization difficult. A feature vector with 512, 1024, or 2048 dimensions cannot be displayed as an ordinary two-dimensional image without losing information. Dimensionality reduction techniques address this problem by mapping high-dimensional vectors into a lower-dimensional space while attempting to preserve selected structural relationships.

Dimensionality reduction is not simply a process of removing unnecessary dimensions. Different algorithms preserve different aspects of the original data geometry. Some methods emphasize global distances, while others focus on local neighborhoods and relationships among nearby samples. Consequently, a two-dimensional embedding should be understood as an approximation of the original feature space rather than a complete representation of its mathematical structure.

Principal Component Analysis (PCA) is a widely used linear dimensionality reduction method and often serves as an initial reference for embedding analysis. PCA identifies directions of maximum variance in the original feature space and projects samples onto a smaller number of orthogonal components. Although PCA is computationally efficient and relatively easy to interpret mathematically, it may not preserve complex nonlinear relationships in CNN embeddings.

t-distributed Stochastic Neighbor Embedding (t-SNE) is a nonlinear dimensionality reduction technique designed primarily for visualizing high-dimensional data. It focuses on preserving local neighborhood relationships by attempting to place similar samples close together in the lower-dimensional representation. t-SNE converts pairwise similarities into probability distributions in both the original and projected spaces, then optimizes the low-dimensional arrangement to reduce the divergence between these distributions.

The central principle of t-SNE is that samples that are close in the original high-dimensional space should generally remain close in the low-dimensional representation. It calculates conditional probabilities that describe the likelihood of one sample selecting another as its neighbor. These probabilities are converted into a symmetric similarity distribution, which becomes the target structure for the lower-dimensional embedding.

In the low-dimensional space, t-SNE uses a Student\'s t-distribution to model similarities between projected samples. The heavy-tailed distribution allows moderately distant points to remain separated and helps reduce the crowding problem that commonly occurs when high-dimensional data is projected into two dimensions. The algorithm then minimizes the Kullback-Leibler divergence between the high-dimensional and low-dimensional similarity distributions through iterative optimization.

One important parameter in t-SNE is perplexity. Perplexity controls the effective number of neighboring samples considered when calculating local similarities. A relatively low perplexity emphasizes smaller local neighborhoods, while a higher value incorporates broader neighborhood relationships. Different perplexity values can produce noticeably different visual structures, so researchers should evaluate multiple settings rather than relying on a single configuration.

The learning rate and number of optimization iterations also influence t-SNE results. An unsuitable learning rate may produce poorly organized embeddings, while insufficient iterations may prevent the optimization process from reaching a stable configuration. Initialization methods, random seeds, and dataset size can further affect the resulting projection. Repeated experiments with different settings help distinguish persistent structural patterns from artifacts introduced by the optimization process.

A particularly important characteristic of t-SNE is that it emphasizes local structure rather than preserving global distances. Two clusters that appear far apart in a t-SNE visualization are not necessarily proportionally more different in the original feature space than two clusters that appear closer together. Similarly, the apparent size and density of clusters may not directly reflect their original high-dimensional distributions. Researchers should therefore avoid interpreting the two-dimensional layout as a precise map of global semantic relationships.

Uniform Manifold Approximation and Projection (UMAP) is another widely used nonlinear dimensionality reduction technique for embedding visualization. UMAP is based on concepts from manifold learning and topological data analysis. It attempts to represent the structure of high-dimensional data through a graph of local relationships and then constructs a lower-dimensional representation that preserves important aspects of this graph.

UMAP begins by identifying nearest neighbors for each sample in the original feature space. It estimates the strength of relationships between neighboring points and constructs a weighted graph representing the local structure of the dataset. This graph approximates the underlying manifold on which the data is distributed. The algorithm then optimizes a lower-dimensional embedding so that important neighborhood relationships are preserved as much as possible.

One important advantage of UMAP is its ability to balance local and broader structural relationships through configurable parameters. The \`n_neighbors\` parameter controls the approximate size of the local neighborhood used to construct the graph. Smaller values emphasize fine-grained local structures, while larger values incorporate broader relationships and may produce more globally organized representations.

The \`min_dist\` parameter controls how tightly points can be packed together in the low-dimensional embedding. A smaller value allows samples to form compact clusters, while a larger value encourages a more distributed arrangement. These settings can significantly influence the visual appearance of class groups and overlapping regions. Their selection should reflect the analysis objective rather than an assumption that visually separated clusters are always preferable.

UMAP also provides computational advantages for many practical datasets. Depending on dataset size, implementation, and parameter configuration, it can generate embeddings more efficiently than t-SNE. It can also support transformations of new samples into an existing embedding when the fitted implementation provides a suitable transform operation. This capability is useful when researchers want to compare new images with an existing feature-space representation.

However, UMAP visualizations also have limitations. The apparent distances between clusters and the density of projected points do not necessarily correspond directly to their original high-dimensional relationships. Different random seeds, neighbor settings, and distance metrics may produce different arrangements. UMAP should therefore be treated as an exploratory visualization tool rather than a definitive measurement of semantic similarity.

The differences between t-SNE and UMAP are important when selecting an embedding visualization method. t-SNE is particularly effective at revealing local neighborhood structures and identifying groups of similar samples. UMAP often provides a useful balance between local neighborhood preservation, broader organization, and computational efficiency. Neither method is universally superior, and the appropriate choice depends on the dataset, embedding characteristics, and research questions.

For CNN interpretability, embedding visualization typically begins by selecting a trained model and extracting feature vectors from a suitable internal layer. The final classification layer is not always the best extraction point because its outputs may be strongly constrained by the training classes. A feature layer immediately before the classification head often provides a useful representation of the learned visual characteristics before the final class decision is applied.

Global Average Pooling (GAP) is commonly used to convert convolutional feature maps into fixed-length embeddings. If a feature map has dimensions \\\\(H \\times W \\times C\\\\), global average pooling calculates the spatial average of each channel and produces a vector with \\\\(C\\\\) dimensions. This representation retains information about channel-level responses while removing explicit spatial dimensions, making it suitable for many embedding analysis workflows.

Another approach is to flatten the feature maps into a single vector. Flattening preserves more spatially distributed activation information but can produce very high-dimensional representations. The resulting vector may contain redundant information and increase computational requirements for dimensionality reduction. Global pooling is often more efficient, although it may discard spatial information that is relevant to certain recognition tasks.

Feature extraction should be performed consistently across all samples. The model should be placed in evaluation mode, and all images should undergo the same preprocessing used during normal inference. Resizing, normalization, color channel ordering, and input resolution must remain consistent. Otherwise, differences in the extracted embeddings may reflect preprocessing variations rather than meaningful differences in visual content.

For a dataset containing multiple classes, each image is passed through the CNN to obtain its embedding vector and corresponding class label. These vectors are collected into a feature matrix in which rows represent samples and columns represent embedding dimensions. The feature matrix is then supplied to PCA, t-SNE, or UMAP to produce a two-dimensional representation that can be examined through scatter plots or other visualization methods.

Class labels are commonly used to assign colors or markers to projected samples. This makes it easier to investigate whether images from the same category form recognizable groups and whether different categories occupy distinguishable regions. However, the class labels should be used only for visualization after feature extraction when the purpose is to examine the learned representation. They should not be introduced into the embedding calculation unless the method explicitly requires supervised information.

Embedding visualization is particularly valuable for evaluating class separability. If samples belonging to different classes form distinct regions, the CNN may have learned representations that distinguish those categories effectively. If multiple classes overlap substantially, their visual features may be difficult to distinguish, or the network may not have learned sufficiently discriminative representations. Such observations can guide further investigation of model architecture, training strategy, and dataset quality.

The analysis becomes more informative when incorrect predictions are included in the embedding visualization. Samples can be categorized as true positives, true negatives, false positives, or false negatives, depending on the task. Their positions may reveal whether classification errors occur near overlapping class boundaries or whether certain incorrect samples occupy unexpected regions of the feature space. This helps connect representation structure with actual prediction failures.

Embedding visualization can also reveal mislabeled or unusual samples. An image assigned to one class may appear in a region dominated by another class. This could indicate incorrect annotation, unusual visual characteristics, data corruption, or a genuine ambiguity between categories. Researchers can inspect these samples individually and determine whether the issue originates from data quality, class definitions, or limitations of the learned representation.

In industrial computer vision, t-SNE and UMAP can help investigate whether CNN embeddings capture meaningful differences among product conditions. Images of normal products may form one region, while defective products may occupy other regions according to their visual characteristics. Different defect types, such as scratches, cracks, contamination, or deformation, may form separate groups or partially overlapping distributions. These patterns can provide useful information about the discriminative capability of the feature extractor.

For manufacturing inspection, embedding visualization can also support the investigation of environmental dependencies. Images captured under different lighting conditions, camera positions, production lines, or background configurations may form separate clusters even when they belong to the same product category. Such separation may indicate that the CNN has encoded acquisition conditions as prominent features. This observation can motivate domain balancing, image augmentation, and improved data collection procedures.

In medical imaging, embedding visualization can help researchers investigate the distribution of images according to disease categories, anatomical structures, acquisition devices, or patient subgroups. However, the resulting clusters should not be interpreted as direct evidence of biological similarity or diagnostic validity. Medical datasets may contain hidden acquisition-related correlations, and these factors can strongly influence learned representations. Domain expertise and independent validation remain essential.

In robotics and Physical AI systems, embedding visualization can provide insight into how perception networks organize representations of objects and environmental conditions. Images captured from different viewpoints, distances, lighting conditions, and levels of occlusion can be projected into the same feature space. Researchers can then examine whether the network maintains consistent representations of the same object despite changes in its visual appearance.

For autonomous systems, embedding analysis may also reveal whether visually similar but operationally different objects are sufficiently separated. For example, objects that share similar shapes but have different functional meanings may occupy overlapping regions in the embedding space. Such findings can indicate a need for additional training data, more discriminative feature learning, or task-specific representation design.

A particularly useful extension is to compare embeddings from different CNN layers. Early convolutional layers may organize samples according to edges, colors, and textures, while deeper layers may produce more class-specific representations. By extracting embeddings from multiple stages and applying the same dimensionality reduction procedure, researchers can investigate how class separation develops through the network hierarchy.

Embedding comparisons can also be used to evaluate transfer learning. A pretrained model may initially organize images according to general visual characteristics learned from a large dataset. After fine-tuning on a specialized domain, the embedding structure may change to reflect task-specific distinctions. Comparing the original and fine-tuned feature spaces can provide evidence about how adaptation modifies internal representations.

When comparing different models, researchers should use consistent datasets, preprocessing, sample selection, and visualization settings. However, embedding coordinates produced by independently fitted t-SNE or UMAP models are not directly aligned. The horizontal and vertical axes do not have fixed semantic meanings, and the orientation, rotation, or reflection of the projected space may differ between experiments. Direct point-by-point comparison therefore requires appropriate alignment or a shared projection strategy.

Embedding visualization should be supported by quantitative measurements. Silhouette score can provide an indication of how well samples fit within their assigned clusters relative to neighboring clusters. Davies-Bouldin index evaluates the relationship between within-cluster dispersion and between-cluster separation. Other useful measurements include nearest-neighbor accuracy, class-wise distance distributions, and linear probe accuracy using the original embeddings.

Linear probing is particularly useful for evaluating the information contained in CNN embeddings. A simple linear classifier is trained on frozen feature vectors to predict class labels. If the linear classifier achieves strong performance, this suggests that the learned embedding contains information that can be separated effectively using a relatively simple decision boundary. This provides a quantitative complement to the visual impression of class separation.

One important limitation of embedding visualization is that two-dimensional projections inevitably lose information from the original high-dimensional space. Samples that appear close together in the projection may be farther apart in the original representation, and samples that appear separated may have more complex relationships than the visualization suggests. Therefore, visual cluster separation should never be treated as a direct substitute for quantitative evaluation in the original feature space.

Another limitation is the sensitivity of nonlinear dimensionality reduction algorithms to parameter settings. Different perplexity values in t-SNE or different neighborhood and minimum-distance settings in UMAP may produce substantially different visual structures. Researchers should conduct sensitivity analysis using multiple configurations and random seeds. Patterns that remain reasonably consistent across experiments are generally more useful for interpretation than structures observed in only one projection.

The number and distribution of samples also influence embedding quality. Highly imbalanced datasets may produce visualizations dominated by majority classes, while rare categories may appear as isolated points or small groups. Subsampling, class-balanced sampling, or separate analysis of minority categories may be necessary. However, sampling decisions should be documented because changing the sample distribution can alter the apparent neighborhood structure.

Embedding visualization can also be misleading when class labels are used without considering the training process. A clearly separated visualization does not necessarily prove that the network learned robust or generalizable features. The representation may encode dataset-specific backgrounds, camera characteristics, or other unintended correlations. Testing embeddings on independent datasets and under changed operating conditions is necessary to evaluate whether the learned structure generalizes.

Ultimately, t-SNE and UMAP provide valuable tools for examining the internal feature spaces of convolutional neural networks. By extracting embeddings from intermediate layers and projecting high-dimensional representations into lower-dimensional spaces, researchers can investigate class separability, feature similarity, data quality, unusual samples, and domain-related variations. When combined with quantitative cluster analysis, nearest-neighbor evaluation, linear probing, and real-world validation, embedding visualization becomes an important component of CNN interpretability and the development of reliable computer vision systems.

임베딩 시각화(Embedding Visualization)는 합성곱 신경망(Convolutional Neural Networks, CNNs)이 내부 특징 공간(Internal Feature Spaces)에서 시각 정보를 어떻게 구성하고 표현하는지 이해하기 위한 중요한 기법이다. 학습 과정에서 CNN은 원시 입력 이미지(Raw Input Images)를 에지(Edges), 텍스처(Textures), 형태(Shapes), 객체의 부분(Object Parts), 의미론적 패턴(Semantic Patterns)과 같은 시각적 특성을 인코딩하는 수치적 특징 벡터(Numerical Feature Vectors)로 변환한다. 이러한 표현은 일반적으로 고차원(High-Dimensional)이며 일반적인 시각화 방법으로 직접 확인하기 어렵다. 임베딩 시각화는 고차원 특징 표현을 2차원 또는 3차원 공간으로 투영함으로써 이러한 문제를 해결한다.

임베딩 시각화의 핵심 목적은 학습된 특징 표현의 기하학적 구성(Geometric Organization)을 조사하는 것이다. 유사한 시각적 특성을 공유하는 이미지들은 임베딩 공간(Embedding Space)에서 서로 가까운 특징 벡터를 생성할 수 있으며, 시각적으로 또는 의미론적으로 서로 다른 이미지들은 더 멀리 위치할 수 있다. 이러한 관계를 조사함으로써 연구자는 CNN이 의미 있는 시각적 구조를 학습했는지, 그리고 내부 표현이 서로 다른 클래스를 효과적으로 구분하는지 분석할 수 있다.

임베딩(Embedding)은 신경망이 입력 샘플로부터 생성하는 수치적 표현이다. CNN에서는 일반적으로 중간 합성곱 계층(Intermediate Convolutional Layer), 전역 풀링 계층(Global Pooling Layer), 또는 최종 분류 헤드(Classification Head) 바로 앞에 위치한 특징 계층(Feature Layer)에서 임베딩을 추출한다. 예를 들어 CNN은 하나의 이미지를 수백 또는 수천 개의 수치값으로 구성된 특징 벡터로 변환할 수 있다. 각 차원은 학습된 표현의 특정 측면을 포착하지만, 개별 차원이 반드시 직접 해석할 수 있는 시각적 개념에 대응하는 것은 아니다.

임베딩 공간은 입력 샘플 간의 유사성을 수학적으로 표현한다. 관련된 패턴을 가진 이미지들은 유사한 활성화 구조를 가지며, 적절한 거리 측정 기준(Distance Metric)을 사용하면 서로 가까운 위치에 놓일 수 있다. 일반적인 유사도 측정 방법에는 유클리드 거리(Euclidean Distance)와 코사인 유사도(Cosine Similarity)가 있다. 유클리드 거리는 특징 벡터 사이의 기하학적 거리를 측정하며, 코사인 유사도는 벡터 방향 사이의 각도 관계를 측정한다. 거리 측정 기준의 선택은 데이터 간의 관계를 해석하는 방식에 영향을 미칠 수 있다.

고차원 임베딩은 높은 표현 능력(Representational Capacity)을 제공하지만, 그 복잡성으로 인해 직접적인 시각화가 어렵다. 512차원, 1024차원 또는 2048차원으로 구성된 특징 벡터는 정보 손실 없이 일반적인 2차원 이미지로 표시할 수 없다. 차원 축소(Dimensionality Reduction) 기법은 원본 데이터의 특정 구조적 관계를 보존하려고 시도하면서 고차원 벡터를 저차원 공간으로 매핑하여 이러한 문제를 해결한다.

차원 축소는 단순히 불필요한 차원을 제거하는 과정이 아니다. 알고리즘마다 원본 데이터의 기하학적 구조에서 서로 다른 측면을 보존한다. 일부 방법은 전역 거리(Global Distances)를 강조하는 반면, 다른 방법은 국소적인 이웃 관계(Local Neighborhoods)와 가까운 샘플 사이의 관계에 집중한다. 따라서 2차원 임베딩은 원래 특징 공간의 완전한 수학적 구조가 아니라 그 구조를 근사한 표현으로 이해해야 한다.

주성분 분석(Principal Component Analysis, PCA)은 널리 사용되는 선형 차원 축소(Linear Dimensionality Reduction) 방법이며, 임베딩 분석의 초기 기준으로 자주 활용된다. PCA는 원본 특징 공간에서 분산이 가장 큰 방향을 식별하고 샘플을 더 적은 수의 직교 성분(Orthogonal Components)에 투영한다. PCA는 계산 효율성이 높고 수학적으로 비교적 이해하기 쉽지만, CNN 임베딩에 존재하는 복잡한 비선형 관계(Nonlinear Relationships)를 보존하지 못할 수 있다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)은 고차원 데이터를 시각화하기 위해 설계된 비선형 차원 축소 기법(Nonlinear Dimensionality Reduction Technique)이다. 이 방법은 유사한 샘플들을 저차원 표현에서 서로 가깝게 배치함으로써 국소적인 이웃 관계를 보존하는 데 중점을 둔다. t-SNE는 원본 공간과 투영 공간에서 쌍별 유사도(Pairwise Similarities)를 확률 분포로 변환한 다음, 두 분포 사이의 차이를 줄이도록 저차원 배치를 최적화한다.

t-SNE의 핵심 원리는 원래의 고차원 공간에서 서로 가까운 샘플들이 저차원 표현에서도 일반적으로 가까운 위치를 유지해야 한다는 것이다. 이 방법은 한 샘플이 다른 샘플을 이웃으로 선택할 가능성을 나타내는 조건부 확률(Conditional Probabilities)을 계산한다. 이러한 확률은 대칭 유사도 분포(Symmetric Similarity Distribution)로 변환되며, 저차원 임베딩을 구성하기 위한 목표 구조가 된다.

저차원 공간에서 t-SNE는 투영된 샘플 사이의 유사도를 모델링하기 위해 스튜던트 t-분포(Student\'s t-Distribution)를 사용한다. 꼬리가 두꺼운 분포(Heavy-Tailed Distribution)는 중간 정도의 거리에 있는 점들이 서로 분리된 상태를 유지하도록 하며, 고차원 데이터를 2차원으로 투영할 때 일반적으로 발생하는 군집 혼잡 문제(Crowding Problem)를 줄이는 데 도움을 준다. 이후 알고리즘은 반복적인 최적화를 통해 고차원 및 저차원 유사도 분포 사이의 쿨백-라이블러 발산(Kullback-Leibler Divergence)을 최소화한다.

t-SNE의 중요한 매개변수 중 하나는 퍼플렉서티(Perplexity)이다. 퍼플렉서티는 국소 유사도를 계산할 때 고려하는 유효한 이웃 샘플의 수를 조절한다. 상대적으로 낮은 퍼플렉서티는 더 작은 국소 이웃에 집중하는 반면, 높은 값은 더 넓은 이웃 관계를 반영한다. 퍼플렉서티 값이 달라지면 시각적 구조도 상당히 달라질 수 있으므로 연구자는 하나의 설정에만 의존하지 말고 여러 설정을 평가해야 한다.

학습률(Learning Rate)과 최적화 반복 횟수(Number of Optimization Iterations) 역시 t-SNE 결과에 영향을 미친다. 적절하지 않은 학습률은 구조화가 제대로 이루어지지 않은 임베딩을 생성할 수 있으며, 반복 횟수가 충분하지 않으면 최적화 과정이 안정적인 구성에 도달하지 못할 수 있다. 초기화 방법(Initialization Methods), 무작위 시드(Random Seeds), 데이터셋 크기 역시 최종 투영 결과에 영향을 줄 수 있다. 서로 다른 설정을 사용하여 반복 실험을 수행하면 최적화 과정에서 발생한 인위적인 결과와 지속적으로 나타나는 구조적 패턴을 구분하는 데 도움을 얻을 수 있다.

t-SNE의 특히 중요한 특징은 전역 구조를 보존하기보다는 국소 구조(Local Structure)를 강조한다는 점이다. t-SNE 시각화에서 멀리 떨어져 있는 두 군집이 원래 특징 공간에서도 반드시 그에 비례하여 더 큰 차이를 가진다는 의미는 아니다. 마찬가지로 군집의 겉보기 크기와 밀도(Density)가 원래 고차원 분포를 직접 반영하는 것도 아니다. 따라서 연구자는 2차원 배치를 전역적인 의미론적 관계(Global Semantic Relationships)를 정확하게 표현하는 지도로 해석해서는 안 된다.

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 임베딩 시각화에 널리 사용되는 또 다른 비선형 차원 축소 기법이다. UMAP은 다양체 학습(Manifold Learning)과 위상 데이터 분석(Topological Data Analysis)의 개념을 기반으로 한다. 이 방법은 국소적인 관계를 그래프로 표현하고, 이 그래프의 중요한 측면을 보존하는 저차원 표현을 구성함으로써 고차원 데이터의 구조를 나타내려고 한다.

UMAP은 원본 특징 공간에서 각 샘플의 최근접 이웃(Nearest Neighbors)을 식별하는 것부터 시작한다. 이웃 점들 사이의 관계 강도를 추정하고 데이터셋의 국소 구조를 표현하는 가중 그래프(Weighted Graph)를 구성한다. 이 그래프는 데이터가 분포하는 기저 다양체(Underlying Manifold)를 근사한다. 이후 알고리즘은 이러한 이웃 관계를 가능한 한 많이 보존하도록 저차원 임베딩을 최적화한다.

UMAP의 중요한 장점 중 하나는 설정 가능한 매개변수를 통해 국소적 관계와 더 광범위한 구조적 관계 사이의 균형을 조절할 수 있다는 점이다. \`n_neighbors\` 매개변수는 그래프를 구성할 때 사용하는 국소 이웃의 대략적인 크기를 조절한다. 작은 값은 세밀한 국소 구조를 강조하며, 큰 값은 더 광범위한 관계를 반영하여 전역적으로 더 잘 구성된 표현을 생성할 수 있다.

\`min_dist\` 매개변수는 저차원 임베딩에서 점들이 얼마나 밀집하여 배치될 수 있는지를 조절한다. 작은 값은 샘플들이 조밀한 군집을 형성하도록 허용하며, 큰 값은 더 분산된 배치를 유도한다. 이러한 설정은 클래스 그룹과 중첩 영역의 시각적 형태에 상당한 영향을 미칠 수 있다. 따라서 시각적으로 분리된 군집이 항상 더 바람직하다는 가정이 아니라 분석 목적을 고려하여 매개변수를 선택해야 한다.

UMAP은 실제 데이터셋의 여러 상황에서 계산상의 장점도 제공한다. 데이터셋 크기, 구현 방식, 매개변수 구성에 따라 t-SNE보다 효율적으로 임베딩을 생성할 수 있다. 또한 학습된 구현이 적절한 변환 연산(Transform Operation)을 제공하는 경우 새로운 샘플을 기존 임베딩 공간에 투영할 수도 있다. 이러한 기능은 연구자가 새로운 이미지를 기존 특징 공간 표현과 비교하려는 경우 유용하다.

그러나 UMAP 시각화에도 한계가 존재한다. 군집 사이의 겉보기 거리와 투영된 점들의 밀도가 원래 고차원 공간의 관계를 반드시 직접적으로 반영하는 것은 아니다. 서로 다른 무작위 시드, 이웃 설정, 거리 측정 기준은 서로 다른 배치를 생성할 수 있다. 따라서 UMAP은 의미론적 유사성을 확정적으로 측정하는 방법이 아니라 탐색적 시각화 도구(Exploratory Visualization Tool)로 취급해야 한다.

t-SNE와 UMAP의 차이점은 임베딩 시각화 방법을 선택할 때 중요하다. t-SNE는 국소적인 이웃 구조를 드러내고 유사한 샘플 그룹을 식별하는 데 특히 효과적이다. UMAP은 국소 이웃 관계 보존, 보다 광범위한 구조적 구성, 계산 효율성 사이에서 유용한 균형을 제공하는 경우가 많다. 어느 방법도 모든 상황에서 절대적으로 우수하지 않으며, 적절한 선택은 데이터셋, 임베딩 특성, 연구 질문에 따라 달라진다.

CNN 해석 가능성(CNN Interpretability)을 위한 임베딩 시각화는 일반적으로 학습된 모델을 선택하고 적절한 내부 계층에서 특징 벡터를 추출하는 것부터 시작한다. 최종 분류 계층(Final Classification Layer)은 학습 클래스에 의해 출력이 강하게 제한될 수 있기 때문에 항상 최적의 추출 지점은 아니다. 분류 헤드 바로 앞에 위치한 특징 계층은 최종 클래스 결정이 적용되기 전의 학습된 시각적 특성을 표현하는 데 유용하다.

전역 평균 풀링(Global Average Pooling, GAP)은 합성곱 특징 맵을 고정 길이 임베딩으로 변환하기 위해 일반적으로 사용된다. 특징 맵의 크기가 \\\\(H \\times W \\times C\\\\)라면 전역 평균 풀링은 각 채널의 공간적 평균을 계산하여 \\\\(C\\\\)차원의 벡터를 생성한다. 이러한 표현은 명시적인 공간 차원을 제거하면서 채널 수준의 반응 정보를 유지하므로 다양한 임베딩 분석 작업에 적합하다.

또 다른 접근 방식은 특징 맵을 하나의 벡터로 평탄화(Flatten)하는 것이다. 평탄화는 공간적으로 분포된 활성화 정보를 더 많이 보존하지만 매우 높은 차원의 표현을 생성할 수 있다. 이렇게 생성된 벡터에는 중복 정보가 포함될 수 있으며 차원 축소를 위한 계산 요구량도 증가한다. 전역 풀링은 일반적으로 더 효율적이지만 특정 인식 작업에 중요한 공간 정보를 일부 제거할 수 있다.

모든 샘플에서 특징 추출(Feature Extraction)은 일관되게 수행해야 한다. 모델은 평가 모드(Evaluation Mode)로 설정하고 모든 이미지에 일반적인 추론에서 사용하는 것과 동일한 전처리를 적용해야 한다. 크기 조정(Resizing), 정규화(Normalization), 색상 채널 순서(Color Channel Ordering), 입력 해상도(Input Resolution)를 일관되게 유지해야 한다. 그렇지 않으면 추출된 임베딩의 차이가 의미 있는 시각적 콘텐츠의 차이가 아니라 전처리 방식의 차이를 반영할 수 있다.

여러 클래스로 구성된 데이터셋에서는 각 이미지를 CNN에 전달하여 임베딩 벡터와 해당 클래스 라벨을 얻는다. 이러한 벡터를 수집하여 행은 샘플을 나타내고 열은 임베딩 차원을 나타내는 특징 행렬(Feature Matrix)을 구성한다. 이후 이 특징 행렬을 PCA, t-SNE 또는 UMAP에 입력하여 산점도(Scatter Plot)나 기타 시각화 방법으로 조사할 수 있는 2차원 표현을 생성한다.

클래스 라벨(Class Labels)은 일반적으로 투영된 샘플에 색상이나 마커를 할당하는 데 사용된다. 이를 통해 동일한 범주의 이미지들이 식별 가능한 그룹을 형성하는지, 서로 다른 범주들이 구분 가능한 영역에 위치하는지 쉽게 조사할 수 있다. 그러나 학습된 표현을 조사하는 것이 목적이라면 특징 추출 이후의 시각화에만 클래스 라벨을 사용해야 한다. 해당 방법이 명시적으로 지도 정보를 요구하지 않는 한 임베딩 계산 자체에 클래스 라벨을 포함해서는 안 된다.

임베딩 시각화는 클래스 분리 가능성(Class Separability)을 평가하는 데 특히 유용하다. 서로 다른 클래스에 속하는 샘플들이 명확하게 구분된 영역을 형성한다면 CNN이 해당 범주들을 효과적으로 구별하는 표현을 학습했을 가능성이 있다. 여러 클래스가 상당히 중첩된다면 시각적 특징을 구분하기 어렵거나 네트워크가 충분히 판별력 있는 표현(Discriminative Representations)을 학습하지 못했을 수 있다. 이러한 관찰은 모델 아키텍처, 학습 전략, 데이터셋 품질을 추가로 조사하는 데 활용할 수 있다.

잘못된 예측을 임베딩 시각화에 포함하면 분석의 유용성이 더욱 높아진다. 작업의 특성에 따라 샘플을 참 양성(True Positives), 참 음성(True Negatives), 거짓 양성(False Positives), 거짓 음성(False Negatives)으로 분류할 수 있다. 이러한 샘플의 위치를 조사하면 분류 오류가 중첩된 클래스 경계 주변에서 발생하는지, 또는 일부 잘못된 샘플이 특징 공간의 예상하지 못한 영역에 위치하는지 확인할 수 있다. 이를 통해 표현 구조와 실제 예측 실패 사이의 관계를 이해할 수 있다.

임베딩 시각화는 잘못 라벨링된 샘플(Mislabeled Samples)이나 비정상 샘플(Unusual Samples)을 발견하는 데도 도움을 줄 수 있다. 하나의 클래스에 할당된 이미지가 다른 클래스가 지배적인 영역에 위치할 수 있다. 이는 잘못된 어노테이션, 비정상적인 시각적 특성, 데이터 손상(Data Corruption), 실제 범주 간 모호성을 나타낼 수 있다. 연구자는 이러한 샘플을 개별적으로 조사하여 문제가 데이터 품질, 클래스 정의, 학습된 표현의 한계 중 어디에서 비롯되었는지 판단할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 t-SNE와 UMAP은 CNN 임베딩이 제품 상태 사이의 의미 있는 차이를 포착하는지 조사하는 데 도움을 줄 수 있다. 정상 제품 이미지는 하나의 영역을 형성하고 결함 제품 이미지는 시각적 특성에 따라 다른 영역에 위치할 수 있다. 긁힘, 균열, 오염, 변형과 같은 서로 다른 결함 유형은 별도의 그룹을 형성하거나 일부 분포가 중첩될 수 있다. 이러한 패턴은 특징 추출기(Feature Extractor)의 판별 능력에 관한 유용한 정보를 제공한다.

제조 검사(Manufacturing Inspection)에서는 임베딩 시각화를 통해 환경적 의존성(Environmental Dependencies)을 조사할 수도 있다. 서로 다른 조명 조건, 카메라 위치, 생산 라인, 배경 구성에서 촬영된 이미지들이 동일한 제품 범주에 속하더라도 서로 다른 군집을 형성할 수 있다. 이러한 분리는 CNN이 이미지 획득 조건(Acquisition Conditions)을 중요한 특징으로 인코딩했을 가능성을 나타낸다. 이러한 관찰은 도메인 균형 조정(Domain Balancing), 이미지 증강(Image Augmentation), 데이터 수집 절차 개선의 필요성을 제시할 수 있다.

의료 영상(Medical Imaging)에서는 질병 범주, 해부학적 구조, 영상 획득 장치, 환자 하위 그룹에 따른 이미지 분포를 조사하는 데 임베딩 시각화를 활용할 수 있다. 그러나 생성된 군집을 생물학적 유사성이나 진단적 타당성에 대한 직접적인 증거로 해석해서는 안 된다. 의료 데이터셋에는 숨겨진 영상 획득 관련 상관관계가 포함될 수 있으며, 이러한 요소는 학습된 표현에 강한 영향을 미칠 수 있다. 따라서 도메인 전문 지식과 독립적인 검증이 여전히 필수적이다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 임베딩 시각화는 인식 네트워크가 객체와 환경 조건의 표현을 어떻게 구성하는지 이해하는 데 도움을 줄 수 있다. 서로 다른 시점(Viewpoints), 거리, 조명 조건, 가림 수준에서 촬영된 이미지를 동일한 특징 공간에 투영할 수 있다. 연구자는 시각적 외형이 변화하더라도 네트워크가 동일한 객체에 대해 일관된 표현을 유지하는지 조사할 수 있다.

자율 시스템(Autonomous Systems)에서는 임베딩 분석을 통해 시각적으로 유사하지만 작동상으로는 다른 객체들이 충분히 구분되는지도 확인할 수 있다. 예를 들어 형태는 유사하지만 기능적 의미가 다른 객체들은 임베딩 공간에서 중첩된 영역에 위치할 수 있다. 이러한 결과는 추가 학습 데이터, 더욱 판별력 있는 특징 학습(Discriminative Feature Learning), 작업별 표현 설계(Task-Specific Representation Design)가 필요하다는 점을 나타낼 수 있다.

특히 유용한 확장 방법은 서로 다른 CNN 계층에서 추출한 임베딩을 비교하는 것이다. 초기 합성곱 계층은 에지, 색상, 텍스처를 기준으로 샘플을 구성할 수 있는 반면, 심층 계층은 클래스에 더욱 특화된 표현을 생성할 수 있다. 여러 단계에서 임베딩을 추출하고 동일한 차원 축소 절차를 적용하면 연구자는 네트워크 계층 구조(Network Hierarchy)를 따라 클래스 분리 능력이 어떻게 발전하는지 조사할 수 있다.

임베딩 비교는 전이 학습(Transfer Learning)을 평가하는 데도 활용할 수 있다. 사전 학습된 모델은 대규모 데이터셋에서 학습한 일반적인 시각적 특성을 기준으로 이미지를 구성할 수 있다. 특수 도메인에 대해 미세 조정(Fine-Tuning)을 수행한 후에는 임베딩 구조가 작업별 차이를 반영하도록 변화할 수 있다. 기존 특징 공간과 미세 조정된 특징 공간을 비교하면 적응 과정이 내부 표현을 어떻게 변화시키는지에 대한 근거를 얻을 수 있다.

서로 다른 모델을 비교할 때는 데이터셋, 전처리, 샘플 선택, 시각화 설정을 일관되게 유지해야 한다. 그러나 독립적으로 학습된 t-SNE 또는 UMAP 모델에서 생성된 임베딩 좌표는 직접 정렬되어 있지 않다. 가로축과 세로축에는 고정된 의미론적 의미가 없으며, 투영된 공간의 방향, 회전, 반전은 실험마다 달라질 수 있다. 따라서 점 단위의 직접 비교를 수행하려면 적절한 정렬(Alignment) 또는 공통 투영 전략(Shared Projection Strategy)이 필요하다.

임베딩 시각화는 정량적 측정값으로 뒷받침해야 한다. 실루엣 점수(Silhouette Score)는 샘플이 인접한 군집과 비교하여 자신에게 할당된 군집에 얼마나 잘 속하는지 평가할 수 있다. 데이비스-볼딘 지수(Davies-Bouldin Index)는 군집 내부의 분산과 군집 간 분리 정도의 관계를 평가한다. 그 밖에 유용한 측정 방법으로 최근접 이웃 정확도(Nearest-Neighbor Accuracy), 클래스별 거리 분포(Class-Wise Distance Distributions), 원본 임베딩을 사용한 선형 프로브 정확도(Linear Probe Accuracy)가 있다.

선형 프로빙(Linear Probing)은 CNN 임베딩에 포함된 정보를 평가하는 데 특히 유용하다. 고정된 특징 벡터(Frozen Feature Vectors)를 사용하여 단순한 선형 분류기를 학습하고 클래스 라벨을 예측한다. 선형 분류기가 높은 성능을 달성한다면, 이는 학습된 임베딩에 비교적 단순한 의사결정 경계(Decision Boundary)를 사용해서도 효과적으로 구분할 수 있는 정보가 포함되어 있음을 의미한다. 이는 클래스 분리 정도에 대한 시각적 인상을 보완하는 정량적 평가를 제공한다.

임베딩 시각화의 중요한 한계 중 하나는 2차원 투영 과정에서 원래의 고차원 공간에 포함된 정보가 필연적으로 손실된다는 점이다. 투영 공간에서 가까워 보이는 샘플들이 원래 표현 공간에서는 더 멀리 떨어져 있을 수 있으며, 서로 분리되어 보이는 샘플들도 실제로는 더 복잡한 관계를 가질 수 있다. 따라서 시각적인 군집 분리를 원래 특징 공간에서 수행하는 정량적 평가의 직접적인 대체 수단으로 취급해서는 안 된다.

또 다른 한계는 비선형 차원 축소 알고리즘이 매개변수 설정에 민감하다는 점이다. t-SNE의 서로 다른 퍼플렉서티 값이나 UMAP의 이웃 및 최소 거리 설정은 상당히 다른 시각적 구조를 생성할 수 있다. 연구자는 여러 설정과 무작위 시드를 사용하여 민감도 분석(Sensitivity Analysis)을 수행해야 한다. 여러 실험에서 합리적으로 일관되게 유지되는 패턴은 단일 투영에서만 관찰되는 구조보다 일반적으로 해석에 더 유용하다.

샘플의 수와 분포 역시 임베딩 품질에 영향을 미친다. 불균형 데이터셋(Imbalanced Dataset)은 다수 클래스가 시각화를 지배하게 만들 수 있으며, 희소 범주(Rare Categories)는 고립된 점이나 작은 그룹으로 나타날 수 있다. 이러한 경우 서브샘플링(Subsampling), 클래스 균형 샘플링(Class-Balanced Sampling), 소수 범주에 대한 별도 분석이 필요할 수 있다. 다만 샘플링 방식은 겉으로 나타나는 이웃 구조를 변화시킬 수 있으므로 모든 샘플링 결정과 조건을 문서화해야 한다.

학습 과정을 고려하지 않고 클래스 라벨만 사용하면 임베딩 시각화가 오해를 유발할 수도 있다. 시각적으로 명확하게 분리된 결과가 나타난다고 해서 네트워크가 강건하거나 일반화 가능한 특징을 학습했다는 사실이 반드시 입증되는 것은 아니다. 해당 표현이 데이터셋에 특화된 배경, 카메라 특성 또는 기타 의도하지 않은 상관관계를 인코딩했을 가능성이 있다. 학습된 구조가 일반화되는지 평가하려면 독립적인 데이터셋과 변화된 운영 조건에서 임베딩을 테스트해야 한다.

궁극적으로 t-SNE와 UMAP은 합성곱 신경망의 내부 특징 공간을 조사하기 위한 가치 있는 도구를 제공한다. 중간 계층에서 임베딩을 추출하고 고차원 표현을 저차원 공간으로 투영함으로써 연구자는 클래스 분리 가능성, 특징 유사성, 데이터 품질, 비정상 샘플, 도메인 관련 변화를 조사할 수 있다. 이러한 임베딩 시각화를 정량적 군집 분석(Quantitative Cluster Analysis), 최근접 이웃 평가(Nearest-Neighbor Evaluation), 선형 프로빙(Linear Probing), 실제 환경 검증(Real-World Validation)과 결합하면 CNN 해석 가능성과 신뢰할 수 있는 컴퓨터 비전 시스템 개발을 위한 중요한 구성 요소가 된다.

## 12.06 Error Case Visualization [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Error case visualization is an essential component of convolutional neural network (CNN) evaluation and interpretability. While aggregate metrics such as accuracy, precision, recall, and mean average precision provide useful summaries of model performance, they cannot fully explain why individual predictions fail. Error case visualization addresses this limitation by examining specific incorrect predictions and presenting the corresponding input images, ground-truth annotations, model outputs, and relevant confidence information. This allows researchers to investigate the actual conditions under which a model succeeds or fails.

The primary objective of error case visualization is to transform numerical evaluation results into interpretable visual evidence. A model may achieve high overall accuracy while consistently failing on particular object categories, lighting conditions, viewpoints, or environmental situations. These weaknesses can remain hidden when performance is summarized using a single metric. By examining individual failure cases, engineers can identify recurring patterns and understand which characteristics of the input data contribute to incorrect predictions.

In a typical CNN evaluation pipeline, each input sample is processed by a trained model and compared with its corresponding ground-truth annotation. The evaluation process produces prediction results, confidence scores, and error classifications. These results can then be organized into visual collections that distinguish correct predictions from different types of failures. The objective is not simply to display incorrect images but to establish a systematic relationship between the observed errors and the underlying model behavior.

An effective error visualization system should preserve the relationship between each input image, its ground-truth label, the predicted output, and the evaluation result. For classification tasks, this may include the true class, predicted class, class probabilities, and prediction confidence. For object detection, it may include predicted bounding boxes, ground-truth boxes, class labels, confidence scores, and matching information. For segmentation, it may include the original image, reference mask, predicted mask, and pixel-level disagreement.

The first step in error case analysis is to define what constitutes an error for the target task. In image classification, an error occurs when the predicted class differs from the ground-truth class. In object detection, errors may involve missed objects, incorrect classifications, inaccurate bounding boxes, or duplicate detections. In semantic segmentation, errors can occur at individual pixels, object boundaries, or entire semantic regions. Each task requires an appropriate definition of failure before meaningful visualization can be performed.

Classification errors can be divided into several categories according to their prediction characteristics. A false positive occurs when a model predicts a class that is not present in the ground truth, while a false negative occurs when an actual class is not successfully identified. In multiclass classification, the confusion matrix provides a structured representation of these relationships. Visualizing representative samples from individual confusion matrix cells helps explain why certain categories are repeatedly confused.

Confidence information is particularly important when investigating classification errors. A model that incorrectly predicts a class with very high confidence behaves differently from a model that produces an uncertain prediction. High-confidence errors may indicate systematic bias, shortcut learning, incorrect labels, or a fundamental limitation in the learned representation. Low-confidence errors may instead reflect ambiguous visual information, overlapping class characteristics, or samples located near classification decision boundaries.

The distinction between confidence and correctness should be preserved throughout the visualization process. A high confidence score does not guarantee that a prediction is correct, and a low confidence score does not necessarily indicate that the model has failed. Confidence calibration should therefore be considered when interpreting prediction results. Reliability diagrams, confidence distributions, and error-specific confidence histograms can provide additional information about the relationship between predicted confidence and actual correctness.

Object detection requires more detailed error categorization because each image may contain multiple objects and predictions. A detection model generates bounding boxes, class predictions, and confidence scores, which must be compared with the ground-truth annotations. Intersection over Union (IoU) is commonly used to measure the spatial overlap between predicted and reference bounding boxes. A detection may be considered a successful match when its class is correct and its IoU exceeds a specified threshold.

False negative detections occur when an annotated object is not detected by the model. These cases may result from small object size, partial occlusion, motion blur, insufficient visual contrast, or limitations in feature extraction. Visualizing missed objects alongside their ground-truth bounding boxes helps determine whether the model failed to recognize the object entirely or generated a prediction with insufficient confidence. Such distinctions are important when selecting appropriate corrective actions.

False positive detections occur when the model identifies an object that does not correspond to a valid ground-truth instance. These errors may be caused by background patterns, reflections, shadows, repeated textures, or visual similarities between different object categories. Overlaying false positive bounding boxes on the original image helps researchers identify the visual patterns that trigger incorrect detections. Repeated false positives in similar environmental regions may indicate that the model has learned unintended contextual correlations.

Localization errors occur when the model identifies the correct object category but predicts an inaccurate bounding box. This may happen when the object is partially visible, has an irregular shape, or occupies only a small portion of the image. Visual comparison between predicted and ground-truth boxes can reveal whether the model systematically produces boxes that are too large, too small, shifted, or poorly aligned with object boundaries. These patterns may indicate limitations in feature resolution or localization learning.

Classification errors within object detection occur when a predicted bounding box overlaps the correct object but is assigned the wrong category. For example, visually similar industrial components may be detected at the correct location but classified as different product types. Such errors should be distinguished from localization failures because their corrective strategies may differ. Additional class-specific training samples, improved feature representations, or revised category definitions may be required.

Duplicate detections are another important error category. A single object may generate multiple overlapping bounding boxes, even when only one valid detection is expected. Non-Maximum Suppression (NMS) is commonly used to reduce duplicate predictions, but inappropriate confidence thresholds or suppression parameters may leave redundant detections or remove valid nearby objects. Visualizing overlapping predictions helps engineers investigate whether these failures originate from model outputs or postprocessing configuration.

Segmentation error visualization focuses on spatial disagreement between predicted masks and reference annotations. A common approach is to generate an error map in which correctly classified pixels and incorrectly classified pixels are represented separately. False positive regions indicate areas incorrectly assigned to a particular class, while false negative regions indicate missing portions of the reference region. These visualizations help reveal whether segmentation failures are concentrated around boundaries or distributed throughout entire objects.

Boundary errors are particularly important in semantic segmentation. A model may correctly identify the general location of an object while producing inaccurate boundaries around its edges. Such errors can occur because of low-resolution feature maps, downsampling operations, interpolation, or insufficient training examples containing complex object shapes. Enlarged visualizations of boundary regions can help identify whether errors originate from imprecise spatial localization or confusion between adjacent semantic categories.

A useful error visualization workflow begins by collecting model predictions and evaluation results for a validation or test dataset. Each sample should retain a unique identifier, original image path, ground-truth annotation, predicted output, confidence information, and relevant evaluation metrics. Keeping these elements together makes it possible to trace each visualization back to the original dataset and reproduce the corresponding evaluation.

After collecting evaluation results, samples can be grouped according to error categories. For classification, groups may include false positives, false negatives, high-confidence errors, low-confidence errors, and frequently confused class pairs. For object detection, groups may include missed detections, false positives, classification errors, localization errors, and duplicate predictions. For segmentation, groups may include boundary failures, missing regions, incorrect regions, and class-specific confusion.

Sorting error cases by confidence, IoU, classification probability, or other task-specific metrics can make the analysis more informative. High-confidence errors deserve particular attention because they indicate situations in which the model strongly favors an incorrect output. Low-IoU detections can reveal systematic localization problems, while samples with large segmentation disagreement can expose difficult spatial structures. Sorting provides a reproducible way to identify the most informative examples for investigation.

Representative error selection is important because displaying every incorrect prediction may produce excessive visual information. Large datasets can contain thousands of errors, many of which represent similar underlying problems. Selecting representative samples from different error categories, confidence ranges, object sizes, and environmental conditions makes the visualization more useful. Clustering similar error cases can further reduce redundancy and expose recurring patterns.

An error visualization panel should present the original input and model output together. In classification, the panel may display the image, ground-truth label, predicted label, confidence score, and probability distribution. In object detection, it should overlay ground-truth and predicted bounding boxes using distinguishable visual styles. In segmentation, it should present the original image, reference mask, predicted mask, and an error overlay. Consistent visual conventions make comparisons easier.

Color coding is useful for distinguishing different prediction outcomes. For object detection, ground-truth boxes and predicted boxes should use clearly distinguishable colors, while false positives and false negatives should be identified separately. In segmentation, different colors can represent correct regions, false positives, and false negatives. The color scheme should remain consistent across all samples so that viewers can interpret visual patterns without repeatedly consulting a legend.

In PyTorch, error case visualization can be integrated with the model evaluation pipeline. During inference, the system records predicted classes, confidence scores, bounding boxes, or segmentation masks together with the corresponding ground-truth annotations. These outputs are then processed using evaluation functions to identify incorrect samples. Selected images can be rendered using libraries such as Matplotlib, OpenCV, or Pillow.

In TensorFlow and Keras, the same workflow can be implemented by collecting model predictions and reference labels during evaluation. Classification outputs can be compared with encoded ground-truth labels, while detection and segmentation outputs require task-specific matching and evaluation procedures. Visualization utilities can then generate image panels, overlays, and summary reports. The important requirement is that the evaluation logic and visualization logic use consistent definitions of correct and incorrect predictions.

Error case visualization should also be connected to dataset metadata. Each image may contain additional information such as camera identity, acquisition date, product type, lighting condition, production line, object size, or environmental context. Combining these metadata fields with prediction errors allows researchers to investigate whether failures are concentrated in particular operating conditions. This can reveal systematic weaknesses that are difficult to detect from image content alone.

Subgroup error analysis is particularly useful when the dataset contains different operating environments or object populations. For example, a model may perform well on images captured under controlled illumination but fail under strong shadows or reflections. Similarly, a detector may recognize large objects reliably while missing small or partially occluded instances. Grouping errors by these characteristics helps distinguish general model limitations from condition-specific failures.

Error visualization can also reveal dataset quality problems. Incorrect labels, inconsistent annotation boundaries, duplicated images, corrupted files, and ambiguous class definitions may all contribute to apparent model failures. If a model repeatedly predicts a category different from the reference annotation while the visual evidence supports the model\'s prediction, the annotation itself may need to be reviewed. Such cases should not automatically be classified as model errors without inspecting the underlying data.

The relationship between training and validation errors is another important aspect of analysis. Training errors may indicate that the model has not sufficiently learned the training distribution, while validation errors may reveal generalization problems. If the model performs well on training images but fails on visually different validation samples, the underlying issue may involve overfitting or insufficient domain diversity. Comparing error visualizations across training, validation, and test datasets can help identify these patterns.

Error case visualization is also useful for investigating class imbalance. Minority classes may exhibit substantially higher error rates even when overall accuracy appears acceptable. By displaying samples from each class and comparing their confidence distributions, researchers can identify categories that receive insufficient attention during training. These findings may motivate class-balanced sampling, targeted augmentation, revised loss weighting, or additional data collection.

In industrial computer vision, error visualization can directly support production quality improvement. A defect detection model may incorrectly classify scratches as cracks, overlook small surface contamination, or confuse normal manufacturing marks with defects. Reviewing representative failure cases helps engineers determine whether the issue originates from insufficient visual resolution, inconsistent annotation, overlapping defect characteristics, or an inadequate training dataset. The analysis can then guide targeted model improvements.

For automated inspection systems, error cases should also be examined according to the operational consequences of each failure. Missing a critical defect may be more serious than incorrectly flagging a normal product for manual inspection. Therefore, visualization should be connected to the cost and severity of different error categories. This allows engineering teams to prioritize failures according to actual production risk rather than treating all incorrect predictions as equally important.

In robotics and Physical AI systems, error visualization can help investigate perception failures under dynamic environmental conditions. Mobile robots and autonomous platforms encounter changing illumination, moving objects, partial occlusion, reflective surfaces, and unfamiliar backgrounds. By organizing failure cases according to these conditions, researchers can identify weaknesses in object recognition, obstacle detection, tracking, and scene understanding. These findings are important because perception errors can propagate into planning and control decisions.

For robotic manipulation, error visualization can focus on object localization, grasp-region detection, and segmentation boundaries. A perception model may identify an object correctly but produce an inaccurate grasp region or fail to distinguish between neighboring objects. Displaying predicted regions alongside reference annotations helps engineers determine whether the model\'s errors originate from object recognition, spatial localization, or insufficient visual resolution.

Temporal error visualization is particularly valuable for video-based and robotic perception systems. A prediction may be correct in one frame but incorrect in subsequent frames because of motion blur, occlusion, or changing viewpoints. By arranging consecutive frames with their predictions and ground-truth annotations, researchers can identify when an error begins, how long it persists, and whether it is associated with a particular motion pattern. This can reveal temporal instability that ordinary image-level metrics may not capture.

Error case visualization should be integrated into an iterative model development process. After identifying recurring failures, engineers can inspect the relevant training samples, revise annotations, collect additional examples, apply targeted augmentation, or modify the model architecture. The updated model should then be evaluated using the same test protocol to determine whether the targeted error categories have improved. This creates a continuous feedback loop between evaluation, diagnosis, data improvement, and model refinement.

It is important to distinguish between error visualization and causal explanation. A displayed image may reveal where a prediction failed, but it does not automatically explain why the model produced that failure. Additional experiments using Grad-CAM, saliency maps, occlusion sensitivity, or embedding analysis can provide complementary evidence about the internal features and image regions associated with the prediction. Combining these methods produces a more comprehensive interpretation of model behavior.

Quantitative summaries should accompany visual error analysis. Useful measurements include per-class accuracy, precision, recall, F1-score, confusion matrix values, detection IoU, mean average precision, and segmentation intersection over union. Error frequency can also be measured across environmental conditions, object sizes, and confidence intervals. These metrics help establish whether visually observed patterns represent systematic problems or isolated examples.

Reproducibility is another important requirement. Every displayed error case should be traceable to a specific dataset sample, model checkpoint, evaluation configuration, and preprocessing pipeline. Model version, input resolution, confidence threshold, IoU threshold, and class mapping should be recorded. Without this information, visual comparisons across experiments may become unreliable because apparent differences could originate from evaluation settings rather than actual model improvements.

Automated reporting can make error visualization more practical for large-scale development. Evaluation pipelines can automatically identify representative failures, generate annotated image panels, organize cases by category, and produce summary reports. Engineers can then review the most significant errors without manually searching through the entire dataset. Such automation is particularly valuable when models are evaluated frequently during development or deployment.

Ultimately, error case visualization transforms model evaluation from a collection of aggregate numerical metrics into a structured investigation of individual prediction failures. By organizing incorrect predictions, displaying ground-truth and model outputs together, examining confidence and localization information, and connecting failures with dataset metadata, researchers can identify recurring weaknesses and their operational causes. When combined with quantitative evaluation and complementary interpretability techniques, error case visualization becomes an essential tool for improving CNN reliability, strengthening data quality, and developing robust computer vision systems.

오류 사례 시각화(Error Case Visualization)는 합성곱 신경망(Convolutional Neural Networks, CNNs)의 평가와 해석 가능성(Interpretability)을 구성하는 필수적인 요소이다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 평균 정밀도(Mean Average Precision)와 같은 종합적인 평가 지표는 모델 성능을 유용하게 요약하지만, 개별 예측이 왜 실패했는지 완전히 설명하지는 못한다. 오류 사례 시각화는 이러한 한계를 보완하기 위해 구체적인 오분류 예측을 조사하고, 해당 입력 이미지, 정답 어노테이션(Ground-Truth Annotations), 모델 출력, 관련 신뢰도 정보를 함께 제시한다. 이를 통해 연구자는 모델이 실제로 어떤 조건에서 성공하거나 실패하는지 조사할 수 있다.

오류 사례 시각화의 주요 목적은 수치적인 평가 결과를 해석 가능한 시각적 증거(Visual Evidence)로 변환하는 것이다. 모델이 전체적으로 높은 정확도를 달성하더라도 특정 객체 범주, 조명 조건, 시점(Viewpoints), 환경적 상황에서 지속적으로 실패할 수 있다. 이러한 약점은 성능을 하나의 지표로 요약할 때 드러나지 않을 수 있다. 개별 실패 사례를 조사하면 엔지니어는 반복적으로 나타나는 패턴을 식별하고 입력 데이터의 어떤 특성이 잘못된 예측에 영향을 미치는지 이해할 수 있다.

일반적인 CNN 평가 파이프라인(Evaluation Pipeline)에서는 각 입력 샘플을 학습된 모델에 전달하고 이에 대응하는 정답 어노테이션과 비교한다. 평가 과정에서는 예측 결과, 신뢰도 점수(Confidence Scores), 오류 분류 결과가 생성된다. 이러한 결과는 올바른 예측과 다양한 유형의 실패를 구분하는 시각적 모음으로 구성할 수 있다. 목적은 단순히 잘못된 이미지를 표시하는 것이 아니라, 관찰된 오류와 그 근본적인 모델 동작 사이의 관계를 체계적으로 파악하는 것이다.

효과적인 오류 시각화 시스템은 각 입력 이미지, 정답 라벨(Ground-Truth Label), 예측 출력(Predicted Output), 평가 결과 사이의 관계를 유지해야 한다. 분류 작업에서는 실제 클래스, 예측 클래스, 클래스 확률(Class Probabilities), 예측 신뢰도(Prediction Confidence)가 포함될 수 있다. 객체 탐지에서는 예측 경계 상자(Predicted Bounding Boxes), 정답 경계 상자(Ground-Truth Boxes), 클래스 라벨, 신뢰도 점수, 매칭 정보가 포함될 수 있다. 분할 작업에서는 원본 이미지, 참조 마스크(Reference Mask), 예측 마스크(Predicted Mask), 픽셀 수준의 불일치(Pixel-Level Disagreement)를 포함할 수 있다.

오류 사례 분석의 첫 번째 단계는 대상 작업에서 오류를 어떻게 정의할 것인지 결정하는 것이다. 이미지 분류(Image Classification)에서는 예측 클래스가 정답 클래스와 다를 때 오류가 발생한다. 객체 탐지(Object Detection)에서는 객체 누락, 잘못된 분류, 부정확한 경계 상자, 중복 탐지 등이 오류에 해당할 수 있다. 의미론적 분할(Semantic Segmentation)에서는 개별 픽셀, 객체 경계 또는 전체 의미 영역에서 오류가 발생할 수 있다. 의미 있는 시각화를 수행하기 전에 각 작업에 적합한 실패 정의가 필요하다.

분류 오류(Classification Errors)는 예측 특성에 따라 여러 유형으로 구분할 수 있다. 거짓 양성(False Positive)은 정답에 존재하지 않는 클래스를 모델이 예측하는 경우이며, 거짓 음성(False Negative)은 실제로 존재하는 클래스를 모델이 성공적으로 식별하지 못하는 경우이다. 다중 클래스 분류(Multiclass Classification)에서는 혼동 행렬(Confusion Matrix)이 이러한 관계를 구조적으로 표현한다. 혼동 행렬의 개별 셀에 해당하는 대표 샘플을 시각화하면 특정 범주가 반복적으로 혼동되는 이유를 설명하는 데 도움을 얻을 수 있다.

분류 오류를 조사할 때 신뢰도 정보(Confidence Information)는 특히 중요하다. 매우 높은 신뢰도로 잘못된 클래스를 예측하는 모델과 불확실한 예측을 생성하는 모델은 서로 다른 방식으로 동작한다. 높은 신뢰도의 오류는 체계적인 편향(Systematic Bias), 지름길 학습(Shortcut Learning), 잘못된 라벨 또는 학습된 표현의 근본적인 한계를 나타낼 수 있다. 반면 낮은 신뢰도의 오류는 모호한 시각 정보, 중첩되는 클래스 특성 또는 분류 의사결정 경계(Classification Decision Boundaries) 주변에 위치한 샘플에서 발생할 수 있다.

신뢰도와 정확성(Correctness)의 차이는 시각화 과정 전체에서 명확하게 유지해야 한다. 높은 신뢰도 점수가 예측의 정확성을 보장하지 않으며, 낮은 신뢰도가 반드시 모델의 실패를 의미하는 것도 아니다. 따라서 예측 결과를 해석할 때 신뢰도 보정(Confidence Calibration)을 고려해야 한다. 신뢰도 다이어그램(Reliability Diagrams), 신뢰도 분포(Confidence Distributions), 오류별 신뢰도 히스토그램(Error-Specific Confidence Histograms)은 예측 신뢰도와 실제 정확성 사이의 관계를 추가적으로 파악하는 데 도움을 준다.

객체 탐지에서는 각 이미지에 여러 객체와 예측 결과가 포함될 수 있으므로 더욱 상세한 오류 분류가 필요하다. 탐지 모델은 경계 상자, 클래스 예측, 신뢰도 점수를 생성하며, 이를 정답 어노테이션과 비교해야 한다. 교집합 대비 합집합(Intersection over Union, IoU)은 예측 경계 상자와 참조 경계 상자 사이의 공간적 중첩 정도를 측정하는 데 일반적으로 사용된다. 클래스가 정확하고 IoU가 지정된 임계값을 초과하면 해당 탐지를 성공적인 매칭으로 간주할 수 있다.

거짓 음성 탐지(False Negative Detection)는 어노테이션된 객체를 모델이 탐지하지 못하는 경우에 발생한다. 이러한 사례는 작은 객체 크기, 부분적인 가림(Partial Occlusion), 모션 블러(Motion Blur), 부족한 시각적 대비, 특징 추출의 한계로 인해 발생할 수 있다. 누락된 객체를 정답 경계 상자와 함께 시각화하면 모델이 객체 자체를 인식하지 못했는지, 아니면 신뢰도가 부족한 예측을 생성했는지 판단하는 데 도움을 얻을 수 있다. 이러한 구분은 적절한 개선 조치를 선택하는 데 중요하다.

거짓 양성 탐지(False Positive Detection)는 모델이 유효한 정답 객체에 대응하지 않는 객체를 식별할 때 발생한다. 이러한 오류는 배경 패턴, 반사, 그림자, 반복적인 텍스처, 서로 다른 객체 범주 사이의 시각적 유사성으로 인해 발생할 수 있다. 원본 이미지 위에 거짓 양성 경계 상자를 중첩하면 연구자는 잘못된 탐지를 유발하는 시각적 패턴을 식별할 수 있다. 유사한 환경 영역에서 거짓 양성이 반복된다면 모델이 의도하지 않은 문맥적 상관관계를 학습했을 가능성이 있다.

위치 추정 오류(Localization Errors)는 모델이 객체의 범주는 올바르게 식별했지만 부정확한 경계 상자를 예측하는 경우에 발생한다. 객체가 부분적으로 보이거나 불규칙한 형태를 가지거나 이미지의 작은 부분만 차지할 때 이러한 문제가 발생할 수 있다. 예측 경계 상자와 정답 경계 상자를 시각적으로 비교하면 모델이 객체보다 지나치게 큰 상자, 지나치게 작은 상자, 이동된 상자 또는 객체 경계와 잘 정렬되지 않은 상자를 생성하는지 확인할 수 있다. 이러한 패턴은 특징 해상도(Feature Resolution) 또는 위치 추정 학습(Localization Learning)의 한계를 나타낼 수 있다.

객체 탐지 내부의 분류 오류(Classification Errors in Object Detection)는 예측 경계 상자가 올바른 객체와 중첩되지만 잘못된 범주가 할당되는 경우에 발생한다. 예를 들어 시각적으로 유사한 산업용 부품이 올바른 위치에서 탐지되었지만 서로 다른 제품 유형으로 분류될 수 있다. 이러한 오류는 위치 추정 실패와 구분해야 한다. 두 오류의 개선 전략은 서로 다를 수 있기 때문이다. 클래스별 추가 학습 샘플, 개선된 특징 표현 또는 수정된 범주 정의가 필요할 수 있다.

중복 탐지(Duplicate Detections)도 중요한 오류 유형이다. 하나의 객체에 대해 유효한 탐지는 하나만 필요하지만 모델이 서로 중첩되는 여러 경계 상자를 생성할 수 있다. 비최대 억제(Non-Maximum Suppression, NMS)는 일반적으로 중복 예측을 줄이는 데 사용되지만, 신뢰도 임계값이나 억제 매개변수가 적절하지 않으면 중복 탐지가 남거나 서로 가까운 유효한 객체가 제거될 수 있다. 중첩된 예측을 시각화하면 엔지니어가 이러한 문제가 모델 출력에서 발생했는지 후처리 설정(Postprocessing Configuration)에서 발생했는지 조사할 수 있다.

분할 오류 시각화(Segmentation Error Visualization)는 예측 마스크와 참조 어노테이션 사이의 공간적 불일치에 초점을 맞춘다. 일반적인 방법은 올바르게 분류된 픽셀과 잘못 분류된 픽셀을 구분하는 오류 맵(Error Map)을 생성하는 것이다. 거짓 양성 영역은 특정 클래스에 잘못 할당된 영역을 나타내며, 거짓 음성 영역은 정답 영역에서 누락된 부분을 나타낸다. 이러한 시각화는 분할 실패가 객체 경계 주변에 집중되어 있는지 또는 객체 전체에 분포하는지 파악하는 데 도움을 준다.

경계 오류(Boundary Errors)는 의미론적 분할에서 특히 중요하다. 모델은 객체의 전반적인 위치를 올바르게 식별하면서도 가장자리 주변의 경계를 부정확하게 생성할 수 있다. 이러한 오류는 저해상도 특징 맵, 다운샘플링 연산(Downsampling Operations), 보간(Interpolation), 복잡한 객체 형태를 포함하는 학습 샘플의 부족으로 발생할 수 있다. 경계 영역을 확대하여 시각화하면 오류가 부정확한 공간적 위치 추정에서 비롯되었는지 또는 인접한 의미 범주 사이의 혼동에서 발생했는지 식별하는 데 도움을 얻을 수 있다.

유용한 오류 시각화 작업 흐름(Error Visualization Workflow)은 검증 데이터셋(Validation Dataset)이나 테스트 데이터셋(Test Dataset)에 대한 모델 예측과 평가 결과를 수집하는 것에서 시작한다. 각 샘플은 고유 식별자, 원본 이미지 경로, 정답 어노테이션, 예측 출력, 신뢰도 정보, 관련 평가 지표를 유지해야 한다. 이러한 요소들을 함께 관리하면 각 시각화를 원본 데이터셋으로 추적하고 해당 평가를 재현할 수 있다.

평가 결과를 수집한 후에는 오류 유형에 따라 샘플을 그룹화할 수 있다. 분류에서는 거짓 양성, 거짓 음성, 높은 신뢰도의 오류, 낮은 신뢰도의 오류, 자주 혼동되는 클래스 쌍 등이 포함될 수 있다. 객체 탐지에서는 탐지 누락, 거짓 양성, 분류 오류, 위치 추정 오류, 중복 탐지 등이 포함될 수 있다. 분할에서는 경계 실패, 영역 누락, 잘못된 영역, 클래스별 혼동 등이 포함될 수 있다.

신뢰도, IoU, 분류 확률 또는 작업별 평가 지표를 기준으로 오류 사례를 정렬하면 분석의 유용성이 높아질 수 있다. 높은 신뢰도의 오류는 모델이 잘못된 출력을 강하게 선호하는 상황을 나타내므로 특히 주의 깊게 조사해야 한다. 낮은 IoU 탐지는 체계적인 위치 추정 문제를 드러낼 수 있으며, 분할 불일치가 큰 샘플은 어려운 공간 구조를 보여줄 수 있다. 정렬은 조사할 가치가 높은 사례를 재현 가능한 방식으로 식별하는 방법을 제공한다.

대표 오류 사례(Representative Error Cases)를 선택하는 것은 중요하다. 잘못된 예측을 모두 표시하면 지나치게 많은 시각 정보가 생성될 수 있기 때문이다. 대규모 데이터셋에는 동일한 근본 문제를 나타내는 수천 개의 오류가 포함될 수 있다. 서로 다른 오류 범주, 신뢰도 범위, 객체 크기, 환경 조건에서 대표 샘플을 선택하면 시각화의 활용도가 높아진다. 유사한 오류 사례를 군집화(Clustering)하면 중복을 줄이고 반복되는 패턴을 더욱 명확하게 드러낼 수 있다.

오류 시각화 패널(Error Visualization Panel)은 원본 입력과 모델 출력을 함께 제시해야 한다. 분류에서는 이미지, 정답 라벨, 예측 라벨, 신뢰도 점수, 확률 분포를 표시할 수 있다. 객체 탐지에서는 서로 구분되는 시각적 스타일을 사용하여 정답 경계 상자와 예측 경계 상자를 중첩해야 한다. 분할에서는 원본 이미지, 참조 마스크, 예측 마스크, 오류 중첩 이미지를 제시해야 한다. 일관된 시각적 표현을 사용하면 결과를 더욱 쉽게 비교할 수 있다.

색상 구분(Color Coding)은 서로 다른 예측 결과를 식별하는 데 유용하다. 객체 탐지에서는 정답 경계 상자와 예측 경계 상자에 명확하게 구분되는 색상을 사용하고, 거짓 양성과 거짓 음성을 별도로 식별해야 한다. 분할에서는 서로 다른 색상을 사용하여 올바른 영역, 거짓 양성, 거짓 음성을 표현할 수 있다. 모든 샘플에서 색상 체계를 일관되게 유지해야 사용자가 매번 범례(Legend)를 확인하지 않고도 시각적 패턴을 이해할 수 있다.

PyTorch에서는 오류 사례 시각화를 모델 평가 파이프라인에 통합할 수 있다. 추론 과정에서 시스템은 예측 클래스, 신뢰도 점수, 경계 상자 또는 분할 마스크를 해당 정답 어노테이션과 함께 기록한다. 이러한 출력은 평가 함수를 통해 처리되어 잘못된 샘플을 식별한다. 선택된 이미지는 Matplotlib, OpenCV, Pillow와 같은 라이브러리를 사용하여 렌더링할 수 있다.

TensorFlow와 Keras에서도 평가 중 모델 예측과 참조 라벨을 수집하여 동일한 작업 흐름을 구현할 수 있다. 분류 출력은 인코딩된 정답 라벨과 비교할 수 있으며, 탐지 및 분할 출력에는 작업별 매칭 및 평가 절차가 필요하다. 이후 시각화 유틸리티(Visualization Utilities)를 사용하여 이미지 패널, 중첩 이미지, 요약 보고서를 생성할 수 있다. 중요한 요구 사항은 평가 로직과 시각화 로직이 올바른 예측과 잘못된 예측에 대해 일관된 정의를 사용해야 한다는 것이다.

오류 사례 시각화는 데이터셋 메타데이터(Dataset Metadata)와도 연결해야 한다. 각 이미지에는 카메라 식별 정보, 촬영 날짜, 제품 유형, 조명 조건, 생산 라인, 객체 크기, 환경적 맥락과 같은 추가 정보가 포함될 수 있다. 이러한 메타데이터 필드를 예측 오류와 결합하면 특정 운영 조건에서 오류가 집중되는지 조사할 수 있다. 이를 통해 이미지 콘텐츠만으로는 발견하기 어려운 체계적인 약점을 확인할 수 있다.

하위 그룹 오류 분석(Subgroup Error Analysis)은 데이터셋에 서로 다른 운영 환경이나 객체 집단이 포함된 경우 특히 유용하다. 예를 들어 모델이 통제된 조명 환경에서 촬영된 이미지에서는 우수한 성능을 보이지만 강한 그림자나 반사 환경에서는 실패할 수 있다. 마찬가지로 탐지 모델은 큰 객체를 안정적으로 인식하면서 작은 객체나 부분적으로 가려진 객체를 놓칠 수 있다. 이러한 특성에 따라 오류를 그룹화하면 일반적인 모델 한계와 특정 조건에서 발생하는 실패를 구분하는 데 도움을 얻을 수 있다.

오류 시각화는 데이터셋 품질 문제도 드러낼 수 있다. 잘못된 라벨, 일관성이 없는 어노테이션 경계, 중복 이미지, 손상된 파일, 모호한 클래스 정의는 모두 겉으로 보이는 모델 실패에 기여할 수 있다. 모델이 정답 어노테이션과 다른 범주를 반복적으로 예측하지만 시각적 증거가 모델의 예측을 뒷받침한다면 어노테이션 자체를 검토해야 할 수 있다. 이러한 사례를 원본 데이터의 확인 없이 자동으로 모델 오류로 분류해서는 안 된다.

학습 오류(Training Errors)와 검증 오류(Validation Errors) 사이의 관계도 분석에서 중요한 측면이다. 학습 오류는 모델이 학습 데이터 분포를 충분히 학습하지 못했음을 나타낼 수 있으며, 검증 오류는 일반화 문제(Generalization Problems)를 드러낼 수 있다. 모델이 학습 이미지에서는 우수한 성능을 보이지만 시각적으로 다른 검증 샘플에서는 실패한다면, 근본적인 문제는 과적합(Overfitting)이나 도메인 다양성 부족과 관련될 수 있다. 학습, 검증, 테스트 데이터셋의 오류 시각화를 비교하면 이러한 패턴을 식별하는 데 도움을 얻을 수 있다.

오류 사례 시각화는 클래스 불균형(Class Imbalance)을 조사하는 데도 유용하다. 전체 정확도는 허용 가능한 수준으로 보이더라도 소수 클래스(Minority Classes)에서는 오류율이 상당히 높을 수 있다. 각 클래스의 샘플을 표시하고 신뢰도 분포를 비교하면 연구자는 학습 과정에서 충분히 고려되지 않은 범주를 식별할 수 있다. 이러한 분석 결과는 클래스 균형 샘플링(Class-Balanced Sampling), 집중적인 데이터 증강(Targeted Augmentation), 손실 가중치 조정(Revised Loss Weighting), 추가 데이터 수집의 필요성을 제시할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 오류 시각화는 생산 품질 개선을 직접적으로 지원할 수 있다. 결함 탐지 모델은 긁힘을 균열로 잘못 분류하거나, 작은 표면 오염을 놓치거나, 정상적인 제조 흔적을 결함으로 혼동할 수 있다. 대표적인 실패 사례를 검토하면 엔지니어는 문제가 부족한 시각적 해상도, 일관성이 없는 어노테이션, 중첩되는 결함 특성, 불충분한 학습 데이터셋 중 어디에서 비롯되었는지 판단할 수 있다. 이후 이러한 분석 결과를 바탕으로 목표가 명확한 모델 개선을 수행할 수 있다.

자동 검사 시스템(Automated Inspection Systems)에서는 각 오류가 운영에 미치는 영향에 따라서도 오류 사례를 조사해야 한다. 중요한 결함을 놓치는 것은 정상 제품을 수동 검사 대상으로 잘못 분류하는 것보다 더 심각할 수 있다. 따라서 시각화는 서로 다른 오류 범주의 비용과 심각도(Cost and Severity)와 연결되어야 한다. 이를 통해 엔지니어링 팀은 모든 잘못된 예측을 동일하게 취급하는 대신 실제 생산 위험을 기준으로 실패 사례의 우선순위를 지정할 수 있다.

로보틱스와 물리적 AI(Physical AI) 시스템에서 오류 시각화는 동적인 환경 조건에서 발생하는 인식 실패를 조사하는 데 도움을 줄 수 있다. 이동 로봇과 자율 플랫폼은 변화하는 조명, 움직이는 객체, 부분적인 가림, 반사 표면, 익숙하지 않은 배경을 마주한다. 이러한 조건에 따라 실패 사례를 구성하면 연구자는 객체 인식, 장애물 탐지, 추적, 장면 이해(Scene Understanding)에서 발생하는 약점을 식별할 수 있다. 인식 오류는 계획 및 제어 의사결정으로 전파될 수 있기 때문에 이러한 분석은 중요하다.

로봇 조작(Robotic Manipulation)에서는 객체 위치 추정, 파지 영역 탐지(Grasp-Region Detection), 분할 경계에 초점을 맞춰 오류를 시각화할 수 있다. 인식 모델은 객체를 정확하게 식별하면서도 부정확한 파지 영역을 생성하거나 인접한 객체들을 구분하지 못할 수 있다. 예측 영역을 정답 어노테이션과 함께 표시하면 엔지니어는 모델 오류가 객체 인식, 공간적 위치 추정, 부족한 시각적 해상도 중 어디에서 발생하는지 판단할 수 있다.

시간적 오류 시각화(Temporal Error Visualization)는 비디오 기반 및 로봇 인식 시스템에서 특히 유용하다. 하나의 프레임에서는 예측이 정확하지만 모션 블러, 가림, 시점 변화로 인해 다음 프레임에서는 잘못된 예측이 발생할 수 있다. 연속된 프레임을 예측 및 정답 어노테이션과 함께 배열하면 연구자는 오류가 언제 시작되는지, 얼마나 지속되는지, 특정 움직임 패턴과 관련이 있는지 식별할 수 있다. 이를 통해 일반적인 이미지 단위 평가 지표로는 포착하기 어려운 시간적 불안정성(Temporal Instability)을 발견할 수 있다.

오류 사례 시각화는 반복적인 모델 개발 프로세스(Iterative Model Development Process)에 통합해야 한다. 반복되는 실패를 식별한 후 엔지니어는 관련 학습 샘플을 조사하고, 어노테이션을 수정하며, 추가 예제를 수집하고, 집중적인 데이터 증강을 적용하거나, 모델 아키텍처를 변경할 수 있다. 업데이트된 모델은 동일한 테스트 프로토콜을 사용하여 다시 평가해야 하며, 이를 통해 목표로 설정한 오류 범주가 개선되었는지 확인해야 한다. 이러한 과정은 평가, 진단, 데이터 개선, 모델 정교화 사이의 지속적인 피드백 루프(Feedback Loop)를 형성한다.

오류 시각화와 인과적 설명(Causal Explanation)은 구분해야 한다. 표시된 이미지는 예측이 어디에서 실패했는지 보여줄 수 있지만, 모델이 왜 그러한 실패를 생성했는지 자동으로 설명하지는 않는다. Grad-CAM, 살리언시 맵, 가림 민감도(Occlusion Sensitivity), 임베딩 분석(Embedding Analysis)을 사용하는 추가 실험은 예측과 연관된 내부 특징 및 이미지 영역에 대한 보완적인 증거를 제공할 수 있다. 이러한 방법을 결합하면 모델 동작을 더욱 종합적으로 해석할 수 있다.

정량적 요약(Quantitative Summaries)은 시각적 오류 분석과 함께 제공해야 한다. 유용한 측정값에는 클래스별 정확도(Per-Class Accuracy), 정밀도, 재현율, F1 점수(F1-Score), 혼동 행렬 값, 탐지 IoU, 평균 정밀도(Mean Average Precision), 분할 교집합 대비 합집합(Segmentation Intersection over Union)이 포함된다. 환경 조건, 객체 크기, 신뢰도 구간에 따른 오류 빈도도 측정할 수 있다. 이러한 지표는 시각적으로 관찰된 패턴이 체계적인 문제인지 아니면 개별적인 사례인지 판단하는 데 도움을 준다.

재현성(Reproducibility)도 중요한 요구 사항이다. 표시되는 모든 오류 사례는 특정 데이터셋 샘플, 모델 체크포인트(Model Checkpoint), 평가 구성, 전처리 파이프라인으로 추적할 수 있어야 한다. 모델 버전, 입력 해상도, 신뢰도 임계값, IoU 임계값, 클래스 매핑(Class Mapping)을 기록해야 한다. 이러한 정보가 없다면 실험 간 시각적 비교에서 실제 모델 개선이 아니라 평가 설정의 차이로 인해 결과가 달라지는 문제가 발생할 수 있다.

자동화된 보고(Automated Reporting)는 대규모 개발 환경에서 오류 시각화를 더욱 실용적으로 활용할 수 있도록 한다. 평가 파이프라인은 대표적인 실패 사례를 자동으로 식별하고, 어노테이션된 이미지 패널을 생성하며, 오류를 범주별로 구성하고, 요약 보고서를 작성할 수 있다. 엔지니어는 전체 데이터셋을 수동으로 검색하지 않고도 가장 중요한 오류를 검토할 수 있다. 이러한 자동화는 개발 또는 배포 과정에서 모델을 자주 평가하는 경우 특히 유용하다.

궁극적으로 오류 사례 시각화는 모델 평가를 종합적인 수치 지표의 집합에서 개별 예측 실패에 대한 체계적인 조사로 전환한다. 잘못된 예측을 구성하고, 정답과 모델 출력을 함께 표시하며, 신뢰도와 위치 추정 정보를 조사하고, 실패 사례를 데이터셋 메타데이터와 연결함으로써 연구자는 반복되는 약점과 그 운영상 원인을 식별할 수 있다. 정량적 평가 및 보완적인 해석 가능성 기법과 결합할 때 오류 사례 시각화는 CNN의 신뢰성을 개선하고 데이터 품질을 강화하며 강건한 컴퓨터 비전 시스템을 개발하기 위한 필수적인 도구가 된다.
