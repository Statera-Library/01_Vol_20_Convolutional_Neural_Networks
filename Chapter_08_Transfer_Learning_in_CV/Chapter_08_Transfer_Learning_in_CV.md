**Volume 20. Convolutional Neural Networks**


# 08. Transfer Learning in CV

## 08.00 Why Transfer Learning Works

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Transfer learning is a fundamental approach in computer vision that enables neural networks to reuse knowledge acquired from previously learned tasks. Instead of training a convolutional neural network (CNN) entirely from random initialization, transfer learning begins with parameters obtained through pretraining on an existing dataset. These parameters contain visual representations that can be adapted to new recognition problems with relatively limited training data.

The effectiveness of transfer learning originates from the hierarchical representation structure of convolutional neural networks. Images from different application domains frequently share fundamental visual characteristics, including edges, textures, contours, geometric structures, and spatial relationships. Although the semantic meaning of individual images may differ considerably, many underlying visual patterns remain sufficiently similar to support knowledge reuse.

During conventional CNN training, convolutional filters gradually learn to identify meaningful patterns through repeated optimization. Early convolutional layers typically capture low-level visual features such as intensity gradients, color transitions, and oriented edges. These features resemble several handcrafted representations used in classical computer vision, including Gabor filters, edge detectors, and local texture descriptors.

Intermediate convolutional layers combine elementary visual features into more complex representations. These layers may respond to repeated textures, geometric arrangements, corners, curves, and recognizable object components. Because such structures appear across numerous image categories, intermediate representations frequently remain useful when a pretrained CNN is transferred from its original training environment to a different application domain.

Deeper convolutional layers generally develop more abstract and task-specific representations. In an image classification network, these representations may correspond to distinctive object components, category characteristics, or combinations of visual patterns associated with particular classes. Their transferability depends on the relationship between the original learning objective and the requirements of the new target task.

This hierarchical organization explains why a CNN trained on a large natural image dataset can provide useful representations for applications that were not explicitly included in its original training process. A network pretrained to recognize everyday objects may already contain filters capable of identifying surface irregularities, mechanical structures, biological textures, and other visual characteristics required by specialized recognition systems.

Transfer learning distinguishes between a source domain and a target domain. The source domain represents the data distribution and learning environment from which the original model acquires knowledge. The target domain represents the new environment in which the model must operate. Successful transfer occurs when knowledge obtained from the source domain contributes positively to learning or generalization within the target domain.

A source task and a target task do not necessarily need to have identical objectives. A CNN originally trained for image classification can provide a backbone for object detection, semantic segmentation, instance segmentation, or visual feature extraction. The transferable component is primarily the learned visual representation rather than the original prediction mechanism or the specific category definitions used during pretraining.

From a mathematical perspective, a CNN can be understood as a parameterized function that transforms an input image into a sequence of increasingly abstract feature representations. Transfer learning initializes this function using parameters that have already been optimized for a meaningful learning objective. Target-domain optimization therefore begins from a structured representation rather than an initially untrained collection of numerical parameters.

This initialization provides an important advantage during gradient-based optimization. Randomly initialized networks must simultaneously discover fundamental visual structures and learn task-specific decision boundaries. Pretrained networks have already acquired many useful visual structures, allowing subsequent optimization to concentrate more directly on the differences between existing representations and the requirements of the target application.

Transfer learning can consequently improve convergence speed and reduce the computational resources required for model development. A pretrained CNN may achieve satisfactory validation performance within substantially fewer training iterations than an equivalent network trained from scratch. However, the magnitude of this improvement depends on source-domain relevance, model architecture, target dataset quality, and the selected adaptation strategy.

Another important explanation for transfer learning is its relationship with sample efficiency. Large convolutional neural networks frequently contain millions of trainable parameters, making reliable optimization difficult when only a small number of labeled images are available. Pretraining provides reusable visual knowledge that reduces the amount of task-specific information that must be acquired directly from the target dataset.

From a statistical learning perspective, pretrained parameters can function as an implicit prior over possible model solutions. Instead of exploring parameter configurations without previously learned visual knowledge, optimization begins within a region associated with meaningful image representations. Freezing selected parameters or constraining their updates can further reduce the effective complexity of the target learning problem.

This reduction in effective learning complexity can improve generalization when the target dataset is small. A randomly initialized CNN may memorize training examples without discovering representations that remain reliable on unseen images. Transfer learning can reduce this tendency by preserving useful visual structures learned from a broader dataset, although it cannot completely eliminate overfitting or compensate for unrepresentative target data.

The diversity of the source dataset strongly influences the quality of transferable representations. Large datasets containing varied objects, backgrounds, viewpoints, illumination conditions, and visual textures encourage networks to learn features that remain useful across different environments. Narrow or highly biased source datasets may instead produce representations that depend excessively on specific visual characteristics or environmental conditions.

ImageNet pretraining represents a widely established example of this principle in convolutional computer vision. CNN architectures such as ResNet, DenseNet, EfficientNet, MobileNet, and ConvNeXt can be initialized using weights obtained from large-scale image classification training. These pretrained backbones provide reusable visual representations that can subsequently support numerous downstream computer vision applications.

Transferable representations can also be acquired through self-supervised learning without requiring manually assigned category labels for every training image. Contrastive learning, masked image modeling, and related approaches encourage networks to capture meaningful relationships within visual data. Depending on the learning objective and dataset, these representations may provide broad transferability across recognition and perception tasks.

The simplest transfer learning strategy uses a pretrained CNN as a fixed feature extractor. Its convolutional parameters remain unchanged while a newly introduced prediction head learns to interpret the extracted representations. This approach is particularly useful when the target dataset is small and the pretrained features already provide sufficient information to distinguish the target categories or estimate the required output variables.

Fine-tuning provides a more flexible adaptation mechanism by allowing some or all pretrained parameters to change during target-domain training. Rather than treating the existing representation as permanently fixed, fine-tuning adjusts convolutional filters to better capture application-specific characteristics. This approach can improve performance when the target domain contains visual structures that are insufficiently represented by the original pretrained model.

The distinction between freezing and unfreezing network layers reflects the balance between knowledge preservation and adaptation. Freezing early layers can preserve broadly useful visual features while allowing deeper layers to specialize in the target task. Progressive unfreezing provides an intermediate strategy in which additional layers become trainable as optimization proceeds and validation results indicate a need for greater adaptability.

Learning rate selection is especially important during fine-tuning because pretrained parameters already encode valuable information. Excessively large parameter updates can disrupt useful representations and reduce the benefits of pretraining. Smaller learning rates for pretrained layers, combined with relatively larger learning rates for newly initialized prediction heads, can support controlled adaptation while preserving relevant visual knowledge.

Transfer learning also depends on the compatibility of input representations. A pretrained CNN designed for three-channel RGB images may require modification when applied to grayscale, thermal, depth, multispectral, or hyperspectral data. Although some spatial features may remain transferable, substantial differences in sensor characteristics can reduce the usefulness of the original input filters and require additional adaptation.

Domain shift represents one of the principal limitations of transfer learning. Differences in illumination, camera configuration, image resolution, viewing angle, texture distribution, and environmental conditions can alter the statistical properties of target images. When these differences become substantial, a pretrained network may respond to irrelevant source-domain characteristics rather than the visual evidence required for reliable target-domain predictions.

Negative transfer occurs when knowledge acquired from the source task reduces performance on the target task. This phenomenon can arise from incompatible visual representations, misleading source-domain correlations, or excessive constraints on pretrained parameters. Consequently, the use of pretrained weights should not be assumed to guarantee superior performance compared with training from scratch under every possible condition.

In industrial computer vision, transfer learning is particularly valuable because specialized training datasets are often expensive to collect and annotate. Manufacturing defects, abnormal assembly conditions, damaged components, and unusual product configurations may occur infrequently. Pretrained CNNs can provide useful initial representations of shapes, textures, boundaries, and structural irregularities before sufficient application-specific examples become available.

Medical imaging and robotic perception provide additional examples of transfer learning under specialized environmental conditions. Medical images may contain anatomical structures and subtle intensity variations, while robotic cameras frequently observe objects from changing viewpoints. In both cases, successful transfer requires careful consideration of sensor characteristics, spatial information, target objectives, and differences between pretraining and deployment environments.

Transfer learning effectiveness should ultimately be established through controlled experimentation. Comparisons between random initialization, fixed feature extraction, partial fine-tuning, and full fine-tuning can reveal how much useful knowledge is transferred. Validation performance, convergence speed, computational cost, robustness, and generalization to independent test data provide complementary evidence for selecting an appropriate adaptation strategy.

The fundamental reason transfer learning works is that visual intelligence contains reusable representational components. Convolutional neural networks do not exclusively memorize the categories encountered during their original training but can also acquire structured features that support related perception tasks. By preserving useful representations and selectively adapting them, transfer learning connects large-scale visual knowledge acquisition with efficient, application-specific computer vision development.

전이 학습(Transfer Learning)은 신경망(Neural Network)이 이전에 학습한 작업에서 획득한 지식을 재사용할 수 있도록 하는 컴퓨터 비전(Computer Vision)의 핵심 접근 방식이다. 합성곱 신경망(Convolutional Neural Network, CNN)을 무작위 초기화(Random Initialization) 상태에서 처음부터 학습시키는 대신, 전이 학습은 기존 데이터셋(Dataset)에 대한 사전 학습(Pretraining)을 통해 획득한 매개변수(Parameter)에서 시작한다. 이러한 매개변수에는 상대적으로 제한된 학습 데이터(Training Data)를 활용하여 새로운 인식 문제에 적응할 수 있는 시각적 표현(Visual Representation)이 포함되어 있다.

전이 학습의 효과는 합성곱 신경망의 계층적 표현 구조(Hierarchical Representation Structure)에서 비롯된다. 서로 다른 응용 도메인(Application Domain)의 이미지들은 에지(Edge), 질감(Texture), 윤곽선(Contour), 기하학적 구조(Geometric Structure), 공간적 관계(Spatial Relationship) 등의 기본적인 시각적 특성을 공유하는 경우가 많다. 개별 이미지의 의미론적 의미(Semantic Meaning)가 상당히 다르더라도, 많은 기저 시각 패턴(Underlying Visual Pattern)은 지식 재사용(Knowledge Reuse)을 지원할 수 있을 정도로 유사하게 유지된다.

일반적인 CNN 학습 과정에서 합성곱 필터(Convolutional Filter)는 반복적인 최적화(Optimization)를 통해 의미 있는 패턴을 점진적으로 식별하도록 학습한다. 초기 합성곱 계층(Early Convolutional Layer)은 일반적으로 밝기 기울기(Intensity Gradient), 색상 전이(Color Transition), 방향성 에지(Oriented Edge)와 같은 저수준 시각 특징(Low-Level Visual Feature)을 추출한다. 이러한 특징은 가보르 필터(Gabor Filter), 에지 검출기(Edge Detector), 지역 질감 기술자(Local Texture Descriptor) 등 고전적 컴퓨터 비전(Classical Computer Vision)에서 사용되는 여러 수작업 특징 표현(Handcrafted Feature Representation)과 유사하다.

중간 합성곱 계층(Intermediate Convolutional Layer)은 기본적인 시각 특징들을 결합하여 더욱 복잡한 표현을 생성한다. 이러한 계층은 반복적인 질감(Repeated Texture), 기하학적 배열(Geometric Arrangement), 모서리(Corner), 곡선(Curve), 인식 가능한 객체 구성 요소(Object Component) 등에 반응할 수 있다. 이러한 구조는 다양한 이미지 범주(Image Category)에서 나타나므로, 사전 학습된 CNN이 기존 학습 환경에서 다른 응용 도메인으로 전이될 때 중간 계층의 표현은 여전히 유용하게 활용되는 경우가 많다.

심층 합성곱 계층(Deep Convolutional Layer)은 일반적으로 더욱 추상적이고 작업 특화된 표현(Task-Specific Representation)을 형성한다. 이미지 분류(Image Classification) 신경망에서 이러한 표현은 특징적인 객체 구성 요소, 범주별 특성(Category Characteristic), 특정 클래스(Class)와 연관된 시각 패턴의 조합에 대응할 수 있다. 이러한 표현의 전이 가능성(Transferability)은 기존 학습 목표(Learning Objective)와 새로운 대상 작업(Target Task)의 요구사항 사이의 관계에 따라 달라진다.

이러한 계층적 구성(Hierarchical Organization)은 대규모 자연 이미지 데이터셋(Natural Image Dataset)에서 학습된 CNN이 기존 학습 과정에 명시적으로 포함되지 않았던 응용 분야에서도 유용한 표현을 제공할 수 있는 이유를 설명한다. 일상적인 객체를 인식하도록 사전 학습된 신경망은 표면 불규칙성(Surface Irregularity), 기계적 구조(Mechanical Structure), 생물학적 질감(Biological Texture) 및 특수 목적 인식 시스템(Specialized Recognition System)에 필요한 다양한 시각적 특성을 식별할 수 있는 필터를 이미 포함하고 있을 수 있다.

전이 학습에서는 원천 도메인(Source Domain)과 대상 도메인(Target Domain)을 구분한다. 원천 도메인은 기존 모델이 지식을 획득하는 데이터 분포(Data Distribution)와 학습 환경(Learning Environment)을 의미한다. 대상 도메인은 모델이 새롭게 동작해야 하는 환경을 의미한다. 성공적인 전이(Successful Transfer)는 원천 도메인에서 획득한 지식이 대상 도메인에서의 학습 또는 일반화(Generalization)에 긍정적으로 기여할 때 발생한다.

원천 작업(Source Task)과 대상 작업(Target Task)이 반드시 동일한 목표를 가질 필요는 없다. 이미지 분류를 위해 학습된 CNN은 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 인스턴스 분할(Instance Segmentation) 또는 시각 특징 추출(Visual Feature Extraction)을 위한 백본(Backbone)으로 활용될 수 있다. 전이 가능한 핵심 구성 요소는 사전 학습 과정에서 사용된 기존 예측 메커니즘(Prediction Mechanism)이나 특정 범주 정의(Category Definition)가 아니라 학습된 시각적 표현이다.

수학적 관점(Mathematical Perspective)에서 CNN은 입력 이미지(Input Image)를 점차 추상화되는 일련의 특징 표현(Feature Representation)으로 변환하는 매개변수화된 함수(Parameterized Function)로 이해할 수 있다. 전이 학습은 의미 있는 학습 목표를 위해 이미 최적화된 매개변수를 사용하여 이러한 함수를 초기화한다. 따라서 대상 도메인에 대한 최적화는 아직 학습되지 않은 수치 매개변수의 집합이 아니라 구조화된 표현(Structured Representation)에서 시작된다.

이러한 초기화(Initialization)는 경사 기반 최적화(Gradient-Based Optimization) 과정에서 중요한 이점을 제공한다. 무작위로 초기화된 신경망은 기본적인 시각 구조를 발견하는 동시에 작업 특화된 결정 경계(Decision Boundary)를 학습해야 한다. 반면 사전 학습된 신경망은 이미 많은 유용한 시각 구조를 획득했기 때문에, 이후의 최적화 과정은 기존 표현과 대상 응용 분야의 요구사항 사이에 존재하는 차이에 더욱 직접적으로 집중할 수 있다.

따라서 전이 학습은 수렴 속도(Convergence Speed)를 향상시키고 모델 개발에 필요한 계산 자원(Computational Resource)을 감소시킬 수 있다. 사전 학습된 CNN은 처음부터 학습된 동일한 구조의 신경망보다 훨씬 적은 학습 반복 횟수(Training Iteration)로 만족스러운 검증 성능(Validation Performance)에 도달할 수 있다. 그러나 이러한 개선의 정도는 원천 도메인의 관련성(Source Domain Relevance), 모델 아키텍처(Model Architecture), 대상 데이터셋의 품질(Target Dataset Quality), 선택된 적응 전략(Adaptation Strategy)에 따라 달라진다.

전이 학습을 설명하는 또 다른 중요한 개념은 표본 효율성(Sample Efficiency)과의 관계이다. 대규모 합성곱 신경망은 수백만 개의 학습 가능한 매개변수(Trainable Parameter)를 포함하는 경우가 많기 때문에, 소수의 레이블이 지정된 이미지(Labeled Image)만으로는 신뢰성 있는 최적화를 수행하기 어렵다. 사전 학습은 재사용 가능한 시각적 지식(Visual Knowledge)을 제공하여 대상 데이터셋에서 직접 획득해야 하는 작업 특화 정보(Task-Specific Information)의 양을 감소시킨다.

통계적 학습(Statistical Learning)의 관점에서 사전 학습된 매개변수는 가능한 모델 해(Model Solution)에 대한 암묵적 사전 정보(Implicit Prior)로 기능할 수 있다. 이전에 학습된 시각적 지식 없이 매개변수 구성을 탐색하는 대신, 최적화는 의미 있는 이미지 표현과 관련된 매개변수 영역에서 시작된다. 선택된 매개변수를 동결(Freezing)하거나 갱신(Update)을 제한하면 대상 학습 문제(Target Learning Problem)의 실질적인 복잡도(Effective Complexity)를 더욱 감소시킬 수 있다.

이러한 실질적인 학습 복잡도(Learning Complexity)의 감소는 대상 데이터셋의 규모가 작을 때 일반화 성능(Generalization Performance)을 향상시킬 수 있다. 무작위로 초기화된 CNN은 새로운 이미지에서도 신뢰성 있게 동작하는 표현을 발견하지 못하고 학습 표본(Training Sample)을 암기할 수 있다. 전이 학습은 더욱 광범위한 데이터셋에서 학습된 유용한 시각 구조를 보존함으로써 이러한 경향을 완화할 수 있지만, 과적합(Overfitting)을 완전히 제거하거나 대표성이 부족한 대상 데이터(Target Data)를 보완할 수 있는 것은 아니다.

원천 데이터셋(Source Dataset)의 다양성(Diversity)은 전이 가능한 표현의 품질에 큰 영향을 미친다. 다양한 객체, 배경(Background), 관측 시점(Viewpoint), 조명 조건(Illumination Condition), 시각적 질감을 포함하는 대규모 데이터셋은 신경망이 서로 다른 환경에서도 유용하게 유지되는 특징을 학습하도록 유도한다. 반면 범위가 제한적이거나 편향된 원천 데이터셋은 특정 시각적 특성이나 환경 조건(Environmental Condition)에 과도하게 의존하는 표현을 생성할 수 있다.

이미지넷 사전 학습(ImageNet Pretraining)은 합성곱 기반 컴퓨터 비전에서 이러한 원리를 보여주는 대표적인 사례이다. ResNet, DenseNet, EfficientNet, MobileNet, ConvNeXt와 같은 CNN 아키텍처는 대규모 이미지 분류 학습(Large-Scale Image Classification Training)을 통해 획득한 가중치(Weight)를 사용하여 초기화할 수 있다. 이러한 사전 학습된 백본(Pretrained Backbone)은 이후 다양한 하위 컴퓨터 비전 응용 분야(Downstream Computer Vision Application)를 지원할 수 있는 재사용 가능한 시각적 표현을 제공한다.

전이 가능한 표현은 모든 학습 이미지에 수동으로 범주 레이블(Category Label)을 지정하지 않고도 자기지도 학습(Self-Supervised Learning)을 통해 획득할 수 있다. 대조 학습(Contrastive Learning), 마스킹 이미지 모델링(Masked Image Modeling) 및 관련 접근 방식은 신경망이 시각 데이터 내부의 의미 있는 관계를 포착하도록 유도한다. 학습 목표와 데이터셋에 따라 이러한 표현은 다양한 인식 작업(Recognition Task)과 지각 작업(Perception Task)에서 폭넓은 전이 가능성을 제공할 수 있다.

가장 단순한 전이 학습 전략은 사전 학습된 CNN을 고정 특징 추출기(Fixed Feature Extractor)로 사용하는 것이다. 합성곱 매개변수(Convolutional Parameter)는 변경하지 않고 유지하며, 새롭게 도입된 예측 헤드(Prediction Head)가 추출된 표현을 해석하도록 학습한다. 이러한 접근 방식은 대상 데이터셋의 규모가 작고, 사전 학습된 특징(Pretrained Feature)이 대상 범주를 구분하거나 필요한 출력 변수(Output Variable)를 추정하기에 충분한 정보를 이미 제공하는 경우에 특히 유용하다.

미세 조정(Fine-Tuning)은 대상 도메인 학습 과정에서 사전 학습된 매개변수의 일부 또는 전체를 변경할 수 있도록 함으로써 더욱 유연한 적응 메커니즘(Adaptation Mechanism)을 제공한다. 기존 표현을 영구적으로 고정된 상태로 취급하는 대신, 미세 조정은 응용 분야에 특화된 특성(Application-Specific Characteristic)을 더욱 효과적으로 포착하도록 합성곱 필터를 조정한다. 이러한 접근 방식은 대상 도메인에 기존 사전 학습 모델이 충분히 표현하지 못하는 시각 구조가 포함되어 있을 때 성능을 향상시킬 수 있다.

신경망 계층의 동결(Freezing)과 동결 해제(Unfreezing) 사이의 구분은 지식 보존(Knowledge Preservation)과 적응(Adaptation) 사이의 균형을 반영한다. 초기 계층을 동결하면 폭넓게 활용 가능한 시각 특징을 보존하면서 심층 계층이 대상 작업에 특화되도록 할 수 있다. 점진적 동결 해제(Progressive Unfreezing)는 최적화가 진행되고 검증 결과에서 더 높은 적응성(Adaptability)이 필요하다고 판단될 때 추가 계층을 학습 가능한 상태로 전환하는 중간 전략을 제공한다.

학습률 선택(Learning Rate Selection)은 사전 학습된 매개변수가 이미 가치 있는 정보를 인코딩(Encoding)하고 있기 때문에 미세 조정 과정에서 특히 중요하다. 지나치게 큰 매개변수 갱신(Parameter Update)은 유용한 표현을 손상시키고 사전 학습의 이점을 감소시킬 수 있다. 사전 학습된 계층에는 작은 학습률(Learning Rate)을 적용하고, 새롭게 초기화된 예측 헤드에는 상대적으로 큰 학습률을 적용함으로써 관련 시각적 지식을 보존하면서 제어된 적응(Controlled Adaptation)을 수행할 수 있다.

전이 학습은 입력 표현(Input Representation)의 호환성(Compatibility)에도 의존한다. 3채널 RGB 이미지(Three-Channel RGB Image)를 처리하도록 설계된 사전 학습 CNN을 회색조(Grayscale), 열화상(Thermal), 깊이(Depth), 다중분광(Multispectral), 초분광(Hyperspectral) 데이터에 적용할 때는 구조적인 수정이 필요할 수 있다. 일부 공간적 특징(Spatial Feature)은 여전히 전이 가능하지만, 센서 특성(Sensor Characteristic)의 상당한 차이는 기존 입력 필터(Input Filter)의 유용성을 감소시키고 추가적인 적응을 요구할 수 있다.

도메인 이동(Domain Shift)은 전이 학습의 주요 한계 중 하나이다. 조명, 카메라 구성(Camera Configuration), 이미지 해상도(Image Resolution), 관측 각도(Viewing Angle), 질감 분포(Texture Distribution), 환경 조건의 차이는 대상 이미지의 통계적 특성(Statistical Property)을 변화시킬 수 있다. 이러한 차이가 상당히 커지면 사전 학습된 신경망은 신뢰성 있는 대상 도메인 예측(Target-Domain Prediction)에 필요한 시각적 증거(Visual Evidence)가 아니라 관련성이 낮은 원천 도메인의 특성에 반응할 수 있다.

부정적 전이(Negative Transfer)는 원천 작업에서 획득한 지식이 대상 작업의 성능을 감소시킬 때 발생한다. 이러한 현상은 호환되지 않는 시각적 표현, 오해를 유발하는 원천 도메인의 상관관계(Source-Domain Correlation), 사전 학습된 매개변수에 대한 과도한 제약(Constraint)으로 인해 발생할 수 있다. 따라서 사전 학습된 가중치를 사용한다고 해서 모든 가능한 조건에서 처음부터 학습하는 방식(Training from Scratch)보다 우수한 성능이 보장된다고 가정해서는 안 된다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 전이 학습은 특수 목적 학습 데이터셋(Specialized Training Dataset)을 수집하고 주석을 지정하는 데 많은 비용이 소요되는 경우가 많기 때문에 특히 가치가 있다. 제조 결함(Manufacturing Defect), 비정상적인 조립 상태(Abnormal Assembly Condition), 손상된 부품(Damaged Component), 비정상적인 제품 구성(Unusual Product Configuration)은 발생 빈도가 낮을 수 있다. 사전 학습된 CNN은 충분한 응용 분야별 표본을 확보하기 전에도 형상(Shape), 질감, 경계(Boundary), 구조적 불규칙성(Structural Irregularity)에 대한 유용한 초기 표현을 제공할 수 있다.

의료 영상(Medical Imaging)과 로봇 지각(Robotic Perception)은 특수한 환경 조건에서 전이 학습이 활용되는 추가적인 사례이다. 의료 영상에는 해부학적 구조(Anatomical Structure)와 미세한 밝기 변화(Subtle Intensity Variation)가 포함될 수 있으며, 로봇 카메라(Robotic Camera)는 변화하는 관측 시점에서 객체를 관찰하는 경우가 많다. 두 경우 모두 성공적인 전이를 위해서는 센서 특성, 공간 정보(Spatial Information), 대상 목표(Target Objective), 사전 학습 환경과 배포 환경(Deployment Environment) 사이의 차이를 신중하게 고려해야 한다.

전이 학습의 효과는 궁극적으로 통제된 실험(Controlled Experiment)을 통해 입증되어야 한다. 무작위 초기화, 고정 특징 추출(Fixed Feature Extraction), 부분 미세 조정(Partial Fine-Tuning), 전체 미세 조정(Full Fine-Tuning) 사이의 비교를 통해 얼마나 많은 유용한 지식이 전이되는지 확인할 수 있다. 검증 성능, 수렴 속도, 계산 비용(Computational Cost), 강건성(Robustness), 독립적인 테스트 데이터(Independent Test Data)에 대한 일반화 성능은 적절한 적응 전략을 선택하기 위한 상호 보완적인 근거를 제공한다.

전이 학습이 효과적으로 동작하는 근본적인 이유는 시각 지능(Visual Intelligence)이 재사용 가능한 표현 구성 요소(Reusable Representational Component)를 포함하고 있기 때문이다. 합성곱 신경망은 기존 학습 과정에서 접한 범주만을 단순히 암기하는 것이 아니라 관련된 지각 작업을 지원할 수 있는 구조화된 특징(Structured Feature)을 획득할 수 있다. 전이 학습은 유용한 표현을 보존하고 이를 선택적으로 적응시킴으로써 대규모 시각적 지식 획득(Large-Scale Visual Knowledge Acquisition)과 효율적인 응용 분야 특화 컴퓨터 비전 개발(Application-Specific Computer Vision Development)을 연결한다.

## 08.01 Pretrained Backbones

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

A pretrained backbone is a neural network component that has already acquired useful feature representations through training on an existing dataset. In convolutional computer vision, the backbone generally consists of convolutional layers and associated architectural blocks responsible for transforming input images into structured feature maps. These representations provide the foundation for developing new visual recognition systems through transfer learning.

The concept of a backbone originates from the functional separation between feature extraction and task-specific prediction. While the backbone extracts meaningful visual information from input images, the prediction head interprets this information according to the requirements of a particular application. This separation allows the same pretrained backbone to support image classification, object detection, semantic segmentation, and other visual perception tasks.

Pretrained backbones are commonly obtained from neural networks trained on large-scale image datasets such as ImageNet. During pretraining, convolutional filters learn to recognize diverse visual patterns, including edges, textures, geometric structures, object components, and semantic characteristics. The resulting parameters encode reusable visual knowledge that can provide a meaningful starting point for subsequent model development.

The internal structure of a pretrained CNN backbone generally follows a hierarchical feature extraction process. Initial layers capture local visual characteristics, intermediate layers combine elementary patterns into more complex structures, and deeper layers generate increasingly abstract representations. This hierarchical organization enables downstream applications to access visual information at different levels of spatial and semantic abstraction.

One of the principal advantages of pretrained backbones is their ability to reduce the amount of target-domain training data required for model development. Instead of learning fundamental visual structures from a limited dataset, the network begins with representations acquired from previous training. This characteristic is particularly valuable in specialized applications where collecting and annotating large quantities of images is difficult or expensive.

ResNet is one of the most widely established pretrained CNN backbone families. Its residual connections allow information and gradients to propagate through deep neural networks more effectively. Architectures such as ResNet-18, ResNet-50, and ResNet-101 provide different levels of representational capacity and computational complexity, making them suitable for applications ranging from lightweight recognition to complex visual perception.

DenseNet introduces a different architectural approach by connecting each layer within a dense block to the feature maps generated by preceding layers. This connectivity encourages feature reuse and supports gradient propagation throughout the network. Pretrained DenseNet backbones can provide useful representations for applications that require detailed visual information, including medical imaging and industrial surface inspection.

EfficientNet backbones are designed around the coordinated scaling of network depth, width, and input image resolution. This compound scaling strategy aims to improve the balance between predictive performance and computational efficiency. Different EfficientNet variants provide a range of model capacities, allowing engineers to select pretrained representations according to available hardware resources and application-specific accuracy requirements.

MobileNet architectures emphasize computational efficiency through operations such as depthwise separable convolution, inverted residual blocks, and lightweight channel transformations. Pretrained MobileNet backbones are particularly suitable for embedded computer vision and mobile applications where memory capacity, energy consumption, and inference latency are important constraints. Their compact structures also support efficient transfer learning workflows.

ConvNeXt represents a modern convolutional backbone family that incorporates architectural design principles influenced by contemporary vision transformers. Its convolutional blocks, normalization strategies, and stage configurations enable competitive visual representation learning while retaining a convolution-based architecture. Pretrained ConvNeXt models can support applications requiring substantial feature extraction capacity and strong recognition performance.

Other backbone families, including ResNeXt, WideResNet, RegNet, and EfficientNetV2, provide alternative architectural trade-offs. Their designs differ in channel organization, network scaling, computational structure, and training efficiency. Selecting a pretrained backbone therefore involves understanding both the quality of its learned representations and the architectural characteristics that influence its behavior in the target environment.

A pretrained backbone should not be identified exclusively by its architecture name. The dataset used during pretraining, learning objective, input resolution, augmentation strategy, optimization configuration, and training duration all influence the resulting representations. Two checkpoints associated with the same CNN architecture may exhibit substantially different transfer learning performance because they have acquired knowledge under different training conditions.

Supervised pretraining typically uses labeled images to optimize a network for category recognition. Self-supervised pretraining instead constructs learning objectives from relationships or structures within the visual data itself. Both approaches can generate reusable backbones, but the characteristics of their representations may differ depending on the learning objective, dataset diversity, and requirements of the downstream task.

The practical use of a pretrained backbone frequently begins by removing or replacing the original classification head. A network trained on ImageNet may contain an output layer designed to distinguish one thousand object categories. When the network is transferred to a new application, this original output structure is generally replaced with a prediction head corresponding to the target categories or required output variables.

Feature extraction from a pretrained backbone can involve either the final representation or intermediate feature maps. Image classification commonly uses a compact representation obtained after global pooling, whereas object detection and segmentation frequently require spatially organized features. Selecting appropriate feature extraction points is therefore essential for preserving the information required by the downstream prediction architecture.

Multi-scale feature extraction is particularly important in applications involving objects of different sizes. Earlier backbone stages generally retain higher spatial resolution, while deeper stages provide stronger semantic abstraction at lower spatial resolution. Feature pyramid networks and related architectures combine representations from multiple backbone stages to support accurate localization and recognition across different object scales.

Input preprocessing must remain compatible with the conditions under which a backbone was pretrained. Image resizing, channel ordering, pixel value scaling, and normalization can substantially influence the activation patterns generated by convolutional layers. Applying incompatible preprocessing may alter the expected input distribution and reduce the effectiveness of pretrained representations even when the network parameters remain unchanged.

Pretrained backbones can be employed in fixed feature extractor mode, where their parameters remain frozen during target-domain training. Only the newly introduced prediction head is optimized. This strategy reduces the number of trainable parameters, lowers training memory requirements, and can provide a stable baseline when the target dataset is relatively small and visually similar to the source dataset.

Fine-tuning allows selected backbone parameters to adapt to the characteristics of the target domain. Engineers may unfreeze deeper stages while preserving earlier convolutional filters, or they may optimize the entire network when sufficient training data is available. The appropriate degree of adaptation depends on domain similarity, dataset size, computational resources, and the observed validation performance.

Special attention should be given to normalization layers when adapting pretrained backbones. Batch normalization maintains running statistics that reflect the distributions observed during training. Freezing convolutional parameters does not automatically prevent these statistics from changing. Consequently, training and evaluation modes must be configured carefully to avoid unintended changes in backbone behavior, particularly when using small training batches.

Backbone selection also requires consideration of computational requirements beyond predictive accuracy. Parameter count, floating-point operations, activation memory, inference latency, and hardware compatibility influence the practical suitability of a network. A backbone that achieves excellent benchmark accuracy may be unsuitable for real-time applications if its computational demands exceed the available processing capacity.

Domain compatibility represents another important selection criterion. A backbone pretrained on natural RGB images may transfer effectively to conventional camera-based applications but require additional adaptation for thermal imaging, depth sensing, or multispectral analysis. When input modalities differ substantially, engineers may need to modify the initial convolutional layer or obtain pretrained weights from a more relevant source domain.

The effectiveness of pretrained backbones should be evaluated through controlled comparisons rather than assumed from published benchmark results. Candidate networks should be assessed using consistent dataset partitions, preprocessing configurations, evaluation metrics, and clearly defined training budgets. Comparisons with randomly initialized models can help determine whether pretraining provides measurable improvements in accuracy, convergence speed, or generalization.

Reproducibility requires documenting the exact pretrained checkpoint, architecture configuration, preprocessing requirements, and parameter freezing strategy used during development. Model licensing and permitted weight redistribution should also be considered when integrating pretrained backbones into commercial systems. These practices ensure that experimental results can be reproduced and that deployed models remain traceable throughout their operational lifecycle.

Pretrained backbones ultimately provide a reusable foundation for constructing efficient and adaptable computer vision systems. Their effectiveness arises from combining established neural network architectures with visual knowledge acquired through previous training. By selecting appropriate backbones and applying suitable feature extraction or fine-tuning strategies, engineers can develop specialized perception systems while reducing unnecessary training effort and improving resource utilization.

사전 학습된 백본(Pretrained Backbone)은 기존 데이터셋(Dataset)에 대한 학습을 통해 이미 유용한 특징 표현(Feature Representation)을 획득한 신경망 구성 요소(Neural Network Component)이다. 합성곱 기반 컴퓨터 비전(Convolutional Computer Vision)에서 백본은 일반적으로 입력 이미지를 구조화된 특징 맵(Structured Feature Map)으로 변환하는 합성곱 계층(Convolutional Layer)과 관련 아키텍처 블록(Architecture Block)으로 구성된다. 이러한 표현은 전이 학습(Transfer Learning)을 통해 새로운 시각 인식 시스템(Visual Recognition System)을 개발하기 위한 기반을 제공한다.

백본의 개념은 특징 추출(Feature Extraction)과 작업 특화 예측(Task-Specific Prediction) 사이의 기능적 분리(Functional Separation)에서 비롯된다. 백본이 입력 이미지에서 의미 있는 시각 정보를 추출하는 동안, 예측 헤드(Prediction Head)는 특정 응용 분야의 요구사항에 따라 이러한 정보를 해석한다. 이러한 분리를 통해 동일한 사전 학습된 백본이 이미지 분류(Image Classification), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation) 및 기타 시각 지각 작업(Visual Perception Task)을 지원할 수 있다.

사전 학습된 백본은 일반적으로 이미지넷(ImageNet)과 같은 대규모 이미지 데이터셋(Large-Scale Image Dataset)에서 학습된 신경망으로부터 획득된다. 사전 학습(Pretraining) 과정에서 합성곱 필터(Convolutional Filter)는 에지(Edge), 질감(Texture), 기하학적 구조(Geometric Structure), 객체 구성 요소(Object Component), 의미론적 특성(Semantic Characteristic) 등 다양한 시각 패턴(Visual Pattern)을 인식하도록 학습한다. 그 결과로 획득된 매개변수(Parameter)는 이후 모델 개발을 위한 의미 있는 출발점을 제공할 수 있는 재사용 가능한 시각적 지식(Reusable Visual Knowledge)을 인코딩한다.

사전 학습된 CNN 백본의 내부 구조(Internal Structure)는 일반적으로 계층적 특징 추출 과정(Hierarchical Feature Extraction Process)을 따른다. 초기 계층(Initial Layer)은 지역적 시각 특성(Local Visual Characteristic)을 포착하고, 중간 계층(Intermediate Layer)은 기본적인 패턴을 더욱 복잡한 구조로 결합하며, 심층 계층(Deep Layer)은 점차 추상화된 표현(Abstract Representation)을 생성한다. 이러한 계층적 구성(Hierarchical Organization)은 하위 응용 분야(Downstream Application)가 서로 다른 수준의 공간적 추상화(Spatial Abstraction)와 의미론적 추상화(Semantic Abstraction)에 해당하는 시각 정보에 접근할 수 있도록 한다.

사전 학습된 백본의 주요 장점 중 하나는 모델 개발에 필요한 대상 도메인 학습 데이터(Target-Domain Training Data)의 양을 감소시킬 수 있다는 것이다. 제한된 데이터셋에서 기본적인 시각 구조를 처음부터 학습하는 대신, 신경망은 이전 학습에서 획득한 표현을 활용하여 시작한다. 이러한 특성은 대량의 이미지를 수집하고 주석을 지정하는 작업(Annotation)이 어렵거나 많은 비용이 소요되는 특수 목적 응용 분야(Specialized Application)에서 특히 가치가 있다.

ResNet은 가장 널리 확립된 사전 학습 CNN 백본 계열(Backbone Family) 중 하나이다. 잔차 연결(Residual Connection)은 정보와 기울기(Gradient)가 심층 신경망(Deep Neural Network)을 통해 더욱 효과적으로 전달될 수 있도록 한다. ResNet-18, ResNet-50, ResNet-101과 같은 아키텍처는 서로 다른 수준의 표현 용량(Representational Capacity)과 계산 복잡도(Computational Complexity)를 제공하므로 경량 인식(Lightweight Recognition)부터 복잡한 시각 지각(Visual Perception)에 이르기까지 다양한 응용 분야에 적합하다.

DenseNet은 밀집 블록(Dense Block) 내부의 각 계층을 이전 계층에서 생성된 특징 맵과 연결하는 차별화된 아키텍처 접근 방식(Architectural Approach)을 도입한다. 이러한 연결 구조(Connectivity)는 특징 재사용(Feature Reuse)을 촉진하고 신경망 전체에서 기울기 전파(Gradient Propagation)를 지원한다. 사전 학습된 DenseNet 백본은 의료 영상(Medical Imaging)과 산업용 표면 검사(Industrial Surface Inspection)를 포함하여 세부적인 시각 정보가 필요한 응용 분야에 유용한 표현을 제공할 수 있다.

EfficientNet 백본은 신경망 깊이(Network Depth), 너비(Network Width), 입력 이미지 해상도(Input Image Resolution)를 조화롭게 확장하도록 설계된다. 이러한 복합 확장 전략(Compound Scaling Strategy)은 예측 성능(Predictive Performance)과 계산 효율성(Computational Efficiency) 사이의 균형을 향상시키는 것을 목표로 한다. 다양한 EfficientNet 변형 모델(Variant)은 여러 수준의 모델 용량(Model Capacity)을 제공하므로 엔지니어는 사용 가능한 하드웨어 자원(Hardware Resource)과 응용 분야별 정확도 요구사항(Accuracy Requirement)에 따라 사전 학습된 표현을 선택할 수 있다.

MobileNet 아키텍처는 깊이별 분리 합성곱(Depthwise Separable Convolution), 역잔차 블록(Inverted Residual Block), 경량 채널 변환(Lightweight Channel Transformation)과 같은 연산을 통해 계산 효율성을 강조한다. 사전 학습된 MobileNet 백본은 메모리 용량(Memory Capacity), 에너지 소비(Energy Consumption), 추론 지연 시간(Inference Latency)이 중요한 제약 조건으로 작용하는 임베디드 컴퓨터 비전(Embedded Computer Vision)과 모바일 응용 분야(Mobile Application)에 특히 적합하다. 또한 이러한 소형 구조(Compact Structure)는 효율적인 전이 학습 작업 흐름(Transfer Learning Workflow)을 지원한다.

ConvNeXt는 현대적인 비전 트랜스포머(Vision Transformer)의 영향을 받은 아키텍처 설계 원칙(Architectural Design Principle)을 통합한 최신 합성곱 백본 계열(Modern Convolutional Backbone Family)을 대표한다. 합성곱 블록(Convolutional Block), 정규화 전략(Normalization Strategy), 스테이지 구성(Stage Configuration)은 합성곱 기반 아키텍처(Convolution-Based Architecture)를 유지하면서 경쟁력 있는 시각 표현 학습(Visual Representation Learning)을 가능하게 한다. 사전 학습된 ConvNeXt 모델은 높은 특징 추출 용량(Feature Extraction Capacity)과 우수한 인식 성능(Recognition Performance)이 필요한 응용 분야를 지원할 수 있다.

ResNeXt, WideResNet, RegNet, EfficientNetV2를 포함한 다른 백본 계열은 대안적인 아키텍처 절충 관계(Architectural Trade-Off)를 제공한다. 이러한 모델의 설계는 채널 구성(Channel Organization), 신경망 확장(Network Scaling), 계산 구조(Computational Structure), 학습 효율성(Training Efficiency) 측면에서 서로 다르다. 따라서 사전 학습된 백본을 선택하려면 학습된 표현의 품질뿐만 아니라 대상 환경(Target Environment)에서 모델의 동작에 영향을 미치는 아키텍처 특성(Architectural Characteristic)도 이해해야 한다.

사전 학습된 백본을 아키텍처의 이름만으로 판단해서는 안 된다. 사전 학습에 사용된 데이터셋, 학습 목표(Learning Objective), 입력 해상도(Input Resolution), 데이터 증강 전략(Data Augmentation Strategy), 최적화 구성(Optimization Configuration), 학습 기간(Training Duration)은 모두 결과적으로 획득되는 표현에 영향을 미친다. 동일한 CNN 아키텍처에 해당하는 두 개의 체크포인트(Checkpoint)도 서로 다른 학습 조건(Training Condition)에서 지식을 획득했기 때문에 상당히 다른 전이 학습 성능(Transfer Learning Performance)을 나타낼 수 있다.

지도 사전 학습(Supervised Pretraining)은 일반적으로 레이블이 지정된 이미지(Labeled Image)를 사용하여 신경망이 범주 인식(Category Recognition)을 수행하도록 최적화한다. 반면 자기지도 사전 학습(Self-Supervised Pretraining)은 시각 데이터 자체에 존재하는 관계 또는 구조로부터 학습 목표를 구성한다. 두 접근 방식 모두 재사용 가능한 백본(Reusable Backbone)을 생성할 수 있지만, 표현의 특성은 학습 목표, 데이터셋의 다양성(Dataset Diversity), 하위 작업(Downstream Task)의 요구사항에 따라 달라질 수 있다.

사전 학습된 백본의 실질적인 활용은 기존 분류 헤드(Classification Head)를 제거하거나 교체하는 과정에서 시작되는 경우가 많다. 이미지넷에서 학습된 신경망은 1,000개의 객체 범주(Object Category)를 구분하도록 설계된 출력 계층(Output Layer)을 포함할 수 있다. 신경망이 새로운 응용 분야로 전이될 때 이러한 기존 출력 구조(Output Structure)는 일반적으로 대상 범주(Target Category) 또는 필요한 출력 변수(Output Variable)에 대응하는 예측 헤드로 교체된다.

사전 학습된 백본에서 특징을 추출하는 과정은 최종 표현(Final Representation) 또는 중간 특징 맵(Intermediate Feature Map)을 활용할 수 있다. 이미지 분류에서는 일반적으로 전역 풀링(Global Pooling) 이후에 획득되는 압축된 표현(Compact Representation)을 사용하는 반면, 객체 검출과 분할에서는 공간적으로 구성된 특징(Spatially Organized Feature)이 필요한 경우가 많다. 따라서 적절한 특징 추출 지점(Feature Extraction Point)을 선택하는 것은 하위 예측 아키텍처(Downstream Prediction Architecture)에 필요한 정보를 보존하는 데 필수적이다.

다중 스케일 특징 추출(Multi-Scale Feature Extraction)은 서로 다른 크기의 객체를 처리하는 응용 분야에서 특히 중요하다. 초기 백본 스테이지(Early Backbone Stage)는 일반적으로 높은 공간 해상도(Spatial Resolution)를 유지하는 반면, 심층 스테이지(Deep Stage)는 낮은 공간 해상도에서 더욱 높은 수준의 의미론적 추상화를 제공한다. 특징 피라미드 네트워크(Feature Pyramid Network, FPN) 및 관련 아키텍처는 여러 백본 스테이지의 표현을 결합하여 서로 다른 객체 스케일(Object Scale)에서 정확한 위치 추정(Localization)과 인식(Recognition)을 지원한다.

입력 전처리(Input Preprocessing)는 백본이 사전 학습된 조건과 호환성을 유지해야 한다. 이미지 크기 조정(Image Resizing), 채널 순서(Channel Ordering), 픽셀 값 스케일링(Pixel Value Scaling), 정규화(Normalization)는 합성곱 계층에서 생성되는 활성화 패턴(Activation Pattern)에 상당한 영향을 미칠 수 있다. 호환되지 않는 전처리를 적용하면 예상 입력 분포(Expected Input Distribution)가 변화하고, 신경망의 매개변수가 변경되지 않더라도 사전 학습된 표현의 효과가 감소할 수 있다.

사전 학습된 백본은 대상 도메인 학습 과정에서 매개변수를 동결된 상태로 유지하는 고정 특징 추출기 모드(Fixed Feature Extractor Mode)로 활용할 수 있다. 이 경우 새롭게 도입된 예측 헤드만 최적화된다. 이러한 전략은 학습 가능한 매개변수(Trainable Parameter)의 수를 감소시키고 학습 메모리 요구량(Training Memory Requirement)을 줄이며, 대상 데이터셋의 규모가 상대적으로 작고 원천 데이터셋(Source Dataset)과 시각적으로 유사할 때 안정적인 기준 모델(Stable Baseline)을 제공할 수 있다.

미세 조정(Fine-Tuning)은 선택된 백본 매개변수가 대상 도메인(Target Domain)의 특성에 적응할 수 있도록 한다. 엔지니어는 초기 합성곱 필터를 보존하면서 심층 스테이지의 동결을 해제(Unfreezing)하거나, 충분한 학습 데이터를 확보한 경우 전체 신경망을 최적화할 수 있다. 적절한 적응 수준(Degree of Adaptation)은 도메인 유사성(Domain Similarity), 데이터셋 규모(Dataset Size), 계산 자원(Computational Resource), 관측된 검증 성능(Validation Performance)에 따라 결정된다.

사전 학습된 백본을 적응시키는 과정에서는 정규화 계층(Normalization Layer)에 특별한 주의를 기울여야 한다. 배치 정규화(Batch Normalization)는 학습 과정에서 관측된 분포를 반영하는 누적 통계량(Running Statistics)을 유지한다. 합성곱 매개변수를 동결한다고 해서 이러한 통계량의 변경이 자동으로 방지되는 것은 아니다. 따라서 특히 작은 학습 배치(Training Batch)를 사용하는 경우 백본의 동작이 의도하지 않게 변경되는 것을 방지하기 위해 학습 모드(Training Mode)와 평가 모드(Evaluation Mode)를 신중하게 구성해야 한다.

백본을 선택할 때는 예측 정확도(Predictive Accuracy) 이외의 계산 요구사항(Computational Requirement)도 고려해야 한다. 매개변수 수(Parameter Count), 부동소수점 연산량(Floating-Point Operations, FLOPs), 활성화 메모리(Activation Memory), 추론 지연 시간, 하드웨어 호환성(Hardware Compatibility)은 신경망의 실질적인 적합성(Practical Suitability)에 영향을 미친다. 우수한 벤치마크 정확도(Benchmark Accuracy)를 달성한 백본이라도 계산 요구량이 사용 가능한 처리 용량(Processing Capacity)을 초과한다면 실시간 응용 분야(Real-Time Application)에는 적합하지 않을 수 있다.

도메인 호환성(Domain Compatibility)은 또 다른 중요한 백본 선택 기준(Backbone Selection Criterion)이다. 자연 RGB 이미지(Natural RGB Image)에서 사전 학습된 백본은 일반적인 카메라 기반 응용 분야(Camera-Based Application)에 효과적으로 전이될 수 있지만, 열화상 영상(Thermal Imaging), 깊이 감지(Depth Sensing), 다중분광 분석(Multispectral Analysis)에서는 추가적인 적응이 필요할 수 있다. 입력 모달리티(Input Modality)가 상당히 다른 경우 엔지니어는 초기 합성곱 계층을 수정하거나 더욱 관련성이 높은 원천 도메인(Source Domain)에서 사전 학습된 가중치(Pretrained Weight)를 확보해야 할 수 있다.

사전 학습된 백본의 효과는 공개된 벤치마크 결과(Published Benchmark Result)만으로 가정하기보다 통제된 비교 실험(Controlled Comparison)을 통해 평가해야 한다. 후보 신경망(Candidate Network)은 일관된 데이터셋 분할(Dataset Partition), 전처리 구성(Preprocessing Configuration), 평가 지표(Evaluation Metric), 명확하게 정의된 학습 예산(Training Budget)을 사용하여 평가해야 한다. 무작위로 초기화된 모델(Randomly Initialized Model)과의 비교를 통해 사전 학습이 정확도(Accuracy), 수렴 속도(Convergence Speed), 일반화(Generalization) 측면에서 측정 가능한 개선을 제공하는지 판단할 수 있다.

재현성(Reproducibility)을 확보하려면 개발 과정에서 사용된 정확한 사전 학습 체크포인트(Pretrained Checkpoint), 아키텍처 구성(Architecture Configuration), 전처리 요구사항(Preprocessing Requirement), 매개변수 동결 전략(Parameter Freezing Strategy)을 문서화해야 한다. 사전 학습된 백본을 상용 시스템(Commercial System)에 통합할 때는 모델 라이선스(Model Licensing)와 허용된 가중치 재배포(Permitted Weight Redistribution) 조건도 고려해야 한다. 이러한 실무 방식은 실험 결과(Experimental Result)를 재현할 수 있도록 하고, 배포된 모델이 전체 운영 수명 주기(Operational Lifecycle)에 걸쳐 추적 가능성(Traceability)을 유지하도록 한다.

사전 학습된 백본은 궁극적으로 효율적이고 적응 가능한 컴퓨터 비전 시스템(Adaptable Computer Vision System)을 구축하기 위한 재사용 가능한 기반(Reusable Foundation)을 제공한다. 이러한 백본의 효과는 확립된 신경망 아키텍처(Neural Network Architecture)와 이전 학습을 통해 획득한 시각적 지식을 결합하는 데서 비롯된다. 엔지니어는 적절한 백본을 선택하고 적합한 특징 추출 또는 미세 조정 전략(Fine-Tuning Strategy)을 적용함으로써 불필요한 학습 노력(Training Effort)을 줄이고 자원 활용 효율성(Resource Utilization)을 향상시키면서 특수 목적 지각 시스템(Specialized Perception System)을 개발할 수 있다.

## 08.02 Feature Extractor Mode [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Feature extractor mode is a transfer learning strategy in which a pretrained convolutional neural network (CNN) is used to generate visual representations without updating its learned parameters. Instead of training the entire network on a new dataset, the pretrained backbone remains fixed while a newly introduced prediction head is optimized for the target task. This approach separates reusable visual knowledge from application-specific learning.

The fundamental principle of feature extractor mode is that pretrained convolutional layers already contain useful representations of visual structures. These representations include edges, textures, geometric patterns, object components, and higher-level semantic characteristics. When the target application shares sufficient visual properties with the source domain, these existing features can provide an effective basis for learning new prediction functions.

A CNN operating in feature extractor mode can be divided into two functional components. The first component is the pretrained backbone, which transforms input images into feature maps or compact feature vectors. The second component is a trainable prediction head, which converts these representations into task-specific outputs. The backbone provides a fixed representation space, while the prediction head learns the relationships required by the target application.

Freezing the backbone is the defining operation of feature extractor mode. Frozen parameters retain their pretrained numerical values throughout target-domain training and are excluded from parameter updates performed by the optimizer. Although the backbone continues to participate in forward propagation, its parameters do not require gradient computation for optimization when no trainable upstream components depend on those gradients.

The prediction head is generally initialized independently of the pretrained backbone. For image classification, it may consist of a single fully connected layer or several layers containing nonlinear activation functions and regularization mechanisms. Its output dimension corresponds to the number of target categories. During training, the prediction head learns to construct decision boundaries within the fixed feature space generated by the backbone.

Feature extractor mode can be understood mathematically as the composition of a fixed feature transformation and a trainable prediction function. An input image is first transformed into a feature representation by the pretrained backbone. The prediction head subsequently maps this representation to the required output. Optimization modifies only the parameters of the prediction function while preserving the original feature transformation.

The reduction in trainable parameters is one of the principal advantages of this approach. A CNN containing millions of parameters may require only a relatively small classification head to be trained for a new application. This substantially reduces the dimensionality of the optimization problem and can improve training stability when the available target dataset is insufficient to support reliable optimization of the entire network.

Feature extractor mode is particularly useful in small dataset scenarios. When only a limited number of labeled images are available, training a large CNN from random initialization can produce severe overfitting. Preserving pretrained representations reduces the amount of visual knowledge that must be learned from the target dataset. However, the quality and diversity of target examples remain important for achieving reliable generalization.

The computational benefits of feature extractor mode arise primarily from eliminating unnecessary backward propagation through the frozen backbone. Although convolutional operations are still required during forward propagation, intermediate activations generally do not need to be retained for backbone gradient calculations. This reduces training memory consumption and computational overhead, enabling experiments on relatively limited hardware resources.

Feature extraction can also be performed independently of prediction head training. In this configuration, every image is processed through the pretrained backbone in advance, and the resulting feature vectors are stored in a feature dataset. Subsequent training operates directly on these stored representations rather than repeatedly processing the original images. This technique is commonly referred to as offline feature extraction or feature caching.

Offline feature extraction is especially advantageous when multiple prediction heads or conventional machine learning algorithms must be evaluated using the same visual representations. Logistic regression, support vector machines, random forests, and multilayer perceptrons can operate on stored CNN features. However, cached representations cannot directly reflect newly applied image augmentations unless the corresponding features are recomputed.

Selecting an appropriate feature extraction point is essential because different backbone layers encode different types of visual information. Earlier layers preserve detailed spatial characteristics, while deeper layers generally provide more abstract semantic representations. For conventional image classification, features obtained immediately before the original classification layer are frequently used because they provide compact and discriminative representations.

Global average pooling is commonly applied to convert spatial feature maps into fixed-length feature vectors. By calculating the average activation within each feature channel, this operation reduces spatial dimensions while retaining information about the presence of learned visual patterns. Although this representation is effective for many classification tasks, it may discard spatial relationships required for precise localization or structural analysis.

For object detection and semantic segmentation, feature extractor mode may preserve intermediate spatial feature maps rather than relying exclusively on globally pooled representations. Multiple backbone stages can provide features at different spatial resolutions and semantic levels. These fixed representations can subsequently be processed by trainable detection heads, segmentation decoders, or feature aggregation modules according to the target objective.

Input preprocessing must remain consistent with the requirements of the selected pretrained backbone. Image resizing, pixel value scaling, channel ordering, and normalization influence the distribution of activations throughout the network. Because frozen convolutional parameters cannot adapt to incompatible input distributions, preprocessing errors can significantly reduce the usefulness of extracted features and degrade downstream prediction performance.

Normalization layers require particular attention when implementing feature extractor mode. Batch normalization contains both learnable parameters and running statistics that may change during training. Freezing learnable parameters alone does not necessarily prevent updates to these statistics. A strictly fixed feature extractor should therefore use appropriate evaluation behavior to preserve the intended normalization characteristics of the pretrained network.

Dropout and other training-dependent operations must also be configured correctly. A frozen backbone operating in training mode may generate different representations for identical input images because of stochastic operations. Setting the backbone to evaluation mode generally produces more consistent feature representations, while the prediction head can remain in training mode to support regularization and parameter optimization.

Feature extractor mode is supported by major deep learning frameworks, including PyTorch and TensorFlow. In PyTorch, backbone parameters can be configured to disable gradient computation and excluded from the optimizer. In TensorFlow and Keras, pretrained layers can be marked as non-trainable before configuring the training procedure. Framework-specific training and evaluation behavior must also be considered independently of parameter freezing.

The optimizer used during feature extractor training should update only the parameters associated with trainable components. Since the prediction head is newly initialized, its learning rate can generally be selected without the same restrictions required for protecting pretrained backbone weights. Nevertheless, excessive learning rates may destabilize head optimization, particularly when feature magnitudes vary substantially or the target dataset contains noisy labels.

The effectiveness of fixed feature extraction depends strongly on the compatibility between source-domain representations and target-domain requirements. A backbone pretrained on natural images may provide excellent features for related object recognition tasks but insufficient representations for specialized sensor data. Significant differences in image statistics, visual structures, or semantic objectives can limit the achievable performance of a fixed representation.

Feature extractor mode cannot directly modify the pretrained filters to capture visual characteristics that were not adequately represented during source training. If important target-domain information is suppressed or discarded by the backbone, increasing the complexity of the prediction head may not resolve the underlying problem. In such cases, partial fine-tuning or full fine-tuning may be necessary to improve representation quality.

In industrial computer vision, fixed feature extraction provides a practical starting point for applications such as product classification, surface inspection, component identification, and visual quality assessment. Pretrained CNNs can generate meaningful representations from relatively small collections of industrial images. Engineers can then evaluate whether these representations distinguish acceptable products from defective or incorrectly assembled components.

Robotic perception systems can similarly benefit from pretrained feature extractors when developing object recognition and environmental perception capabilities. Fixed CNN representations may support rapid adaptation to new object categories without requiring extensive backbone retraining. Nevertheless, changing illumination, camera viewpoints, motion blur, and environmental conditions must be considered when evaluating the reliability of extracted visual features.

Feature extractor mode also provides a valuable experimental baseline for comparing different pretrained backbones. By freezing each candidate network and training equivalent prediction heads under consistent conditions, engineers can investigate the usefulness of their existing representations. This approach helps distinguish representation quality from improvements that might otherwise result from extensive target-domain optimization.

Evaluation should consider classification accuracy, precision, recall, F1-score, and other metrics appropriate to the target task. Training time, memory consumption, feature dimensionality, and inference latency provide additional evidence of practical suitability. A backbone with fewer trainable parameters during adaptation does not necessarily have lower inference costs, because its complete feature extraction computation remains necessary during deployment.

Feature extractor mode ultimately represents a controlled and resource-efficient form of transfer learning that preserves previously acquired visual knowledge while introducing task-specific prediction capabilities. Its effectiveness depends on representation quality, domain compatibility, preprocessing consistency, and prediction head design. It provides a practical foundation for small dataset learning and establishes a meaningful baseline before more flexible fine-tuning strategies are considered.

특징 추출기 모드(Feature Extractor Mode)는 사전 학습된 합성곱 신경망(Pretrained Convolutional Neural Network, CNN)의 학습된 매개변수(Parameter)를 갱신하지 않고 시각적 표현(Visual Representation)을 생성하는 전이 학습 전략(Transfer Learning Strategy)이다. 새로운 데이터셋(Dataset)에 대해 전체 신경망을 학습시키는 대신, 사전 학습된 백본(Pretrained Backbone)은 고정된 상태로 유지하고 새롭게 도입된 예측 헤드(Prediction Head)만 대상 작업(Target Task)에 맞게 최적화한다. 이러한 접근 방식은 재사용 가능한 시각적 지식(Reusable Visual Knowledge)과 응용 분야 특화 학습(Application-Specific Learning)을 분리한다.

특징 추출기 모드의 기본 원리는 사전 학습된 합성곱 계층(Pretrained Convolutional Layer)이 이미 시각 구조(Visual Structure)에 대한 유용한 표현을 포함하고 있다는 것이다. 이러한 표현에는 에지(Edge), 질감(Texture), 기하학적 패턴(Geometric Pattern), 객체 구성 요소(Object Component), 고수준 의미론적 특성(High-Level Semantic Characteristic)이 포함된다. 대상 응용 분야(Target Application)가 원천 도메인(Source Domain)과 충분한 시각적 특성을 공유하는 경우, 이러한 기존 특징은 새로운 예측 함수(Prediction Function)를 학습하기 위한 효과적인 기반을 제공할 수 있다.

특징 추출기 모드에서 동작하는 CNN은 두 가지 기능적 구성 요소(Functional Component)로 구분할 수 있다. 첫 번째 구성 요소는 입력 이미지를 특징 맵(Feature Map) 또는 압축된 특징 벡터(Compact Feature Vector)로 변환하는 사전 학습된 백본이다. 두 번째 구성 요소는 이러한 표현을 작업 특화 출력(Task-Specific Output)으로 변환하는 학습 가능한 예측 헤드(Trainable Prediction Head)이다. 백본은 고정된 표현 공간(Fixed Representation Space)을 제공하며, 예측 헤드는 대상 응용 분야에 필요한 관계를 학습한다.

백본 동결(Backbone Freezing)은 특징 추출기 모드를 정의하는 핵심 연산이다. 동결된 매개변수(Frozen Parameter)는 대상 도메인 학습(Target-Domain Training) 과정 전체에서 사전 학습된 수치 값을 유지하며, 최적화 알고리즘(Optimizer)이 수행하는 매개변수 갱신(Parameter Update)에서 제외된다. 백본은 순전파(Forward Propagation)에 계속 참여하지만, 학습 가능한 선행 구성 요소(Trainable Upstream Component)가 해당 기울기에 의존하지 않는 경우 백본의 매개변수를 최적화하기 위한 기울기 계산(Gradient Computation)은 필요하지 않다.

예측 헤드는 일반적으로 사전 학습된 백본과 독립적으로 초기화(Initialization)된다. 이미지 분류(Image Classification)의 경우 단일 완전 연결 계층(Fully Connected Layer) 또는 비선형 활성화 함수(Nonlinear Activation Function)와 정규화 메커니즘(Regularization Mechanism)을 포함하는 여러 계층으로 구성될 수 있다. 출력 차원(Output Dimension)은 대상 범주(Target Category)의 수에 대응한다. 학습 과정에서 예측 헤드는 백본이 생성한 고정 특징 공간(Fixed Feature Space) 내부에 결정 경계(Decision Boundary)를 구성하도록 학습한다.

특징 추출기 모드는 수학적으로 고정된 특징 변환(Fixed Feature Transformation)과 학습 가능한 예측 함수(Trainable Prediction Function)의 합성(Composition)으로 이해할 수 있다. 입력 이미지(Input Image)는 먼저 사전 학습된 백본을 통해 특징 표현(Feature Representation)으로 변환된다. 이후 예측 헤드는 이러한 표현을 필요한 출력으로 매핑(Mapping)한다. 최적화(Optimization)는 기존 특징 변환을 보존하면서 예측 함수의 매개변수만 수정한다.

학습 가능한 매개변수(Trainable Parameter)의 감소는 이러한 접근 방식의 주요 장점 중 하나이다. 수백만 개의 매개변수를 포함하는 CNN이라도 새로운 응용 분야를 위해서는 상대적으로 작은 분류 헤드(Classification Head)만 학습하면 될 수 있다. 이는 최적화 문제(Optimization Problem)의 차원(Dimensionality)을 상당히 감소시키며, 사용 가능한 대상 데이터셋(Target Dataset)이 전체 신경망의 신뢰성 있는 최적화를 지원하기에 충분하지 않은 경우 학습 안정성(Training Stability)을 향상시킬 수 있다.

특징 추출기 모드는 소규모 데이터셋 환경(Small Dataset Scenario)에서 특히 유용하다. 제한된 수의 레이블이 지정된 이미지(Labeled Image)만 사용할 수 있는 경우, 대규모 CNN을 무작위 초기화(Random Initialization) 상태에서 학습시키면 심각한 과적합(Overfitting)이 발생할 수 있다. 사전 학습된 표현(Pretrained Representation)을 보존하면 대상 데이터셋에서 새롭게 학습해야 하는 시각적 지식의 양을 감소시킬 수 있다. 그러나 신뢰성 있는 일반화(Generalization)를 달성하기 위해서는 대상 표본(Target Sample)의 품질과 다양성이 여전히 중요하다.

특징 추출기 모드의 계산상 이점(Computational Benefit)은 주로 동결된 백본을 통과하는 불필요한 역전파(Backward Propagation)를 제거하는 데서 발생한다. 순전파 과정에서는 여전히 합성곱 연산(Convolution Operation)이 필요하지만, 일반적으로 백본의 기울기를 계산하기 위해 중간 활성화(Intermediate Activation)를 보존할 필요는 없다. 이는 학습 메모리 소비량(Training Memory Consumption)과 계산 오버헤드(Computational Overhead)를 감소시켜 상대적으로 제한된 하드웨어 자원(Hardware Resource)에서도 실험을 수행할 수 있도록 한다.

특징 추출은 예측 헤드 학습(Prediction Head Training)과 독립적으로 수행할 수도 있다. 이러한 구성에서는 모든 이미지를 사전 학습된 백본을 통해 미리 처리하고, 그 결과로 생성된 특징 벡터를 특징 데이터셋(Feature Dataset)에 저장한다. 이후 학습은 원본 이미지(Original Image)를 반복적으로 처리하는 대신 저장된 표현을 직접 사용하여 수행된다. 이러한 기법은 일반적으로 오프라인 특징 추출(Offline Feature Extraction) 또는 특징 캐싱(Feature Caching)이라고 한다.

오프라인 특징 추출은 동일한 시각적 표현을 사용하여 여러 예측 헤드 또는 전통적인 기계 학습 알고리즘(Conventional Machine Learning Algorithm)을 평가해야 하는 경우에 특히 유리하다. 로지스틱 회귀(Logistic Regression), 서포트 벡터 머신(Support Vector Machine, SVM), 랜덤 포레스트(Random Forest), 다층 퍼셉트론(Multilayer Perceptron, MLP)은 저장된 CNN 특징을 활용하여 동작할 수 있다. 그러나 캐싱된 표현(Cached Representation)은 해당 특징을 다시 계산하지 않는 한 새롭게 적용된 이미지 증강(Image Augmentation)을 직접 반영할 수 없다.

서로 다른 백본 계층(Backbone Layer)은 서로 다른 유형의 시각 정보를 인코딩(Encoding)하기 때문에 적절한 특징 추출 지점(Feature Extraction Point)을 선택하는 것이 필수적이다. 초기 계층(Early Layer)은 세부적인 공간적 특성(Spatial Characteristic)을 보존하는 반면, 심층 계층(Deep Layer)은 일반적으로 더욱 추상적인 의미론적 표현(Semantic Representation)을 제공한다. 일반적인 이미지 분류에서는 기존 분류 계층(Classification Layer) 직전에 획득되는 특징이 압축적이고 판별력 있는 표현(Discriminative Representation)을 제공하기 때문에 자주 사용된다.

전역 평균 풀링(Global Average Pooling, GAP)은 공간적 특징 맵(Spatial Feature Map)을 고정 길이 특징 벡터(Fixed-Length Feature Vector)로 변환하기 위해 일반적으로 사용된다. 각 특징 채널(Feature Channel) 내부의 평균 활성화(Average Activation)를 계산함으로써, 이러한 연산은 학습된 시각 패턴의 존재에 관한 정보를 유지하면서 공간 차원(Spatial Dimension)을 감소시킨다. 이러한 표현은 많은 분류 작업(Classification Task)에서 효과적이지만, 정밀한 위치 추정(Precise Localization)이나 구조적 분석(Structural Analysis)에 필요한 공간적 관계(Spatial Relationship)를 손실시킬 수 있다.

객체 검출(Object Detection)과 의미론적 분할(Semantic Segmentation)의 경우, 특징 추출기 모드는 전역 풀링된 표현(Globally Pooled Representation)에만 의존하는 대신 중간 공간 특징 맵(Intermediate Spatial Feature Map)을 보존할 수 있다. 여러 백본 스테이지(Backbone Stage)는 서로 다른 공간 해상도(Spatial Resolution)와 의미론적 수준(Semantic Level)의 특징을 제공할 수 있다. 이러한 고정 표현(Fixed Representation)은 이후 대상 목표(Target Objective)에 따라 학습 가능한 검출 헤드(Detection Head), 분할 디코더(Segmentation Decoder), 특징 집계 모듈(Feature Aggregation Module)을 통해 처리될 수 있다.

입력 전처리(Input Preprocessing)는 선택된 사전 학습 백본의 요구사항과 일관성을 유지해야 한다. 이미지 크기 조정(Image Resizing), 픽셀 값 스케일링(Pixel Value Scaling), 채널 순서(Channel Ordering), 정규화(Normalization)는 신경망 전체의 활성화 분포(Activation Distribution)에 영향을 미친다. 동결된 합성곱 매개변수(Frozen Convolutional Parameter)는 호환되지 않는 입력 분포(Input Distribution)에 적응할 수 없기 때문에, 전처리 오류(Preprocessing Error)는 추출된 특징의 유용성을 크게 감소시키고 하위 작업의 예측 성능(Downstream Prediction Performance)을 저하시킬 수 있다.

특징 추출기 모드를 구현할 때는 정규화 계층(Normalization Layer)에 특별한 주의를 기울여야 한다. 배치 정규화(Batch Normalization)는 학습 가능한 매개변수와 학습 과정에서 변경될 수 있는 누적 통계량(Running Statistics)을 모두 포함한다. 학습 가능한 매개변수를 동결하는 것만으로 이러한 통계량의 갱신이 반드시 방지되는 것은 아니다. 따라서 엄격하게 고정된 특징 추출기(Fixed Feature Extractor)는 사전 학습된 신경망의 의도된 정규화 특성(Normalization Characteristic)을 보존하기 위해 적절한 평가 모드 동작(Evaluation Behavior)을 사용해야 한다.

드롭아웃(Dropout)과 기타 학습 의존적 연산(Training-Dependent Operation)도 올바르게 구성해야 한다. 학습 모드(Training Mode)에서 동작하는 동결된 백본은 확률적 연산(Stochastic Operation)으로 인해 동일한 입력 이미지에 대해서도 서로 다른 표현을 생성할 수 있다. 백본을 평가 모드(Evaluation Mode)로 설정하면 일반적으로 더욱 일관된 특징 표현을 생성할 수 있으며, 예측 헤드는 정규화(Regularization)와 매개변수 최적화(Parameter Optimization)를 지원하기 위해 학습 모드로 유지할 수 있다.

특징 추출기 모드는 PyTorch와 TensorFlow를 포함한 주요 딥러닝 프레임워크(Deep Learning Framework)에서 지원된다. PyTorch에서는 백본 매개변수의 기울기 계산을 비활성화(Disable Gradient Computation)하고 최적화 알고리즘에서 제외하도록 구성할 수 있다. TensorFlow와 Keras에서는 학습 절차(Training Procedure)를 구성하기 전에 사전 학습된 계층을 학습 불가능한 상태(Non-Trainable State)로 지정할 수 있다. 프레임워크별 학습 및 평가 동작(Framework-Specific Training and Evaluation Behavior)도 매개변수 동결과 독립적으로 고려해야 한다.

특징 추출기 학습(Feature Extractor Training)에서 사용되는 최적화 알고리즘은 학습 가능한 구성 요소와 관련된 매개변수만 갱신해야 한다. 예측 헤드는 새롭게 초기화되므로 일반적으로 사전 학습된 백본 가중치(Pretrained Backbone Weight)를 보호하기 위해 요구되는 것과 동일한 제약 없이 학습률(Learning Rate)을 선택할 수 있다. 그럼에도 불구하고 지나치게 높은 학습률은 예측 헤드의 최적화를 불안정하게 만들 수 있으며, 특히 특징의 크기(Feature Magnitude)가 크게 달라지거나 대상 데이터셋에 잡음이 포함된 레이블(Noisy Label)이 존재하는 경우 이러한 문제가 발생할 수 있다.

고정 특징 추출(Fixed Feature Extraction)의 효과는 원천 도메인 표현(Source-Domain Representation)과 대상 도메인 요구사항(Target-Domain Requirement) 사이의 호환성(Compatibility)에 크게 의존한다. 자연 이미지(Natural Image)에서 사전 학습된 백본은 관련된 객체 인식 작업(Object Recognition Task)에 우수한 특징을 제공할 수 있지만, 특수 목적 센서 데이터(Specialized Sensor Data)에 대해서는 불충분한 표현을 제공할 수 있다. 이미지 통계량(Image Statistics), 시각 구조, 의미론적 목표(Semantic Objective)의 상당한 차이는 고정된 표현으로 달성할 수 있는 성능을 제한할 수 있다.

특징 추출기 모드는 원천 학습(Source Training) 과정에서 충분히 표현되지 않았던 시각적 특성을 포착하기 위해 사전 학습된 필터(Pretrained Filter)를 직접 수정할 수 없다. 중요한 대상 도메인 정보(Target-Domain Information)가 백본에 의해 억제되거나 제거되는 경우, 예측 헤드의 복잡도(Prediction Head Complexity)를 증가시키더라도 근본적인 문제가 해결되지 않을 수 있다. 이러한 경우 표현 품질(Representation Quality)을 향상시키기 위해 부분 미세 조정(Partial Fine-Tuning) 또는 전체 미세 조정(Full Fine-Tuning)이 필요할 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)에서 고정 특징 추출은 제품 분류(Product Classification), 표면 검사(Surface Inspection), 부품 식별(Component Identification), 시각적 품질 평가(Visual Quality Assessment)와 같은 응용 분야에 실용적인 출발점을 제공한다. 사전 학습된 CNN은 상대적으로 적은 수의 산업용 이미지(Industrial Image)로부터 의미 있는 표현을 생성할 수 있다. 이후 엔지니어는 이러한 표현이 정상 제품(Acceptable Product)과 결함 제품(Defective Product) 또는 잘못 조립된 부품(Incorrectly Assembled Component)을 구분할 수 있는지 평가할 수 있다.

로봇 지각 시스템(Robotic Perception System)도 객체 인식(Object Recognition)과 환경 지각(Environmental Perception) 기능을 개발할 때 사전 학습된 특징 추출기의 이점을 활용할 수 있다. 고정된 CNN 표현(Fixed CNN Representation)은 광범위한 백본 재학습(Backbone Retraining) 없이 새로운 객체 범주(Object Category)에 대한 신속한 적응(Rapid Adaptation)을 지원할 수 있다. 그럼에도 불구하고 추출된 시각 특징의 신뢰성(Reliability)을 평가할 때는 변화하는 조명(Illumination), 카메라 관측 시점(Camera Viewpoint), 움직임 흐림(Motion Blur), 환경 조건(Environmental Condition)을 고려해야 한다.

특징 추출기 모드는 서로 다른 사전 학습 백본을 비교하기 위한 유용한 실험 기준(Experimental Baseline)도 제공한다. 각 후보 신경망(Candidate Network)을 동결하고 일관된 조건에서 동등한 예측 헤드를 학습시킴으로써, 엔지니어는 기존 표현의 유용성을 조사할 수 있다. 이러한 접근 방식은 표현 자체의 품질과 광범위한 대상 도메인 최적화(Target-Domain Optimization)에서 비롯될 수 있는 성능 개선을 구분하는 데 도움을 준다.

평가(Evaluation)에서는 분류 정확도(Classification Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score) 및 대상 작업에 적합한 기타 평가 지표(Evaluation Metric)를 고려해야 한다. 학습 시간(Training Time), 메모리 소비량(Memory Consumption), 특징 차원(Feature Dimensionality), 추론 지연 시간(Inference Latency)은 실질적인 적합성(Practical Suitability)을 판단하기 위한 추가적인 근거를 제공한다. 적응 과정에서 학습 가능한 매개변수가 적은 백본이라고 해서 반드시 추론 비용(Inference Cost)이 낮은 것은 아니다. 배포(Deployment) 과정에서도 전체 특징 추출 연산(Feature Extraction Computation)이 여전히 필요하기 때문이다.

특징 추출기 모드는 궁극적으로 이전에 획득한 시각적 지식을 보존하면서 작업 특화 예측 기능(Task-Specific Prediction Capability)을 도입하는 제어된 자원 효율적 전이 학습(Resource-Efficient Transfer Learning) 방식을 대표한다. 이러한 접근 방식의 효과는 표현 품질, 도메인 호환성(Domain Compatibility), 전처리 일관성(Preprocessing Consistency), 예측 헤드 설계(Prediction Head Design)에 따라 달라진다. 특징 추출기 모드는 소규모 데이터셋 학습(Small Dataset Learning)을 위한 실용적인 기반을 제공하며, 더욱 유연한 미세 조정 전략(Fine-Tuning Strategy)을 고려하기 전에 의미 있는 기준 모델(Baseline Model)을 확립할 수 있도록 한다.

## 08.03 Fine Tuning Mode [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Fine-tuning mode is a transfer learning strategy in which a pretrained convolutional neural network (CNN) is adapted to a new target task by updating some or all of its previously learned parameters. Unlike feature extractor mode, which preserves the backbone as a fixed representation generator, fine-tuning allows the internal feature representations to evolve according to the characteristics and requirements of the target dataset.

The fundamental objective of fine-tuning is to preserve useful knowledge acquired during pretraining while modifying representations that are insufficiently aligned with the target application. A pretrained CNN already contains filters capable of recognizing various visual structures. Fine-tuning adjusts these filters through gradient-based optimization so that the network becomes more sensitive to relevant target-domain characteristics.

Fine-tuning begins with a pretrained backbone rather than a randomly initialized network. The initial parameters provide a structured starting point within the model\'s parameter space, reducing the need to rediscover fundamental visual patterns. During subsequent training, the target-domain loss function generates gradients that guide the adaptation of existing representations and newly introduced prediction components.

The hierarchical organization of CNN representations plays an important role in fine-tuning. Earlier convolutional layers generally capture fundamental visual characteristics such as edges, color transitions, and textures, while deeper layers encode increasingly complex and task-specific patterns. Consequently, different network stages may require different degrees of adaptation depending on the relationship between the source and target domains.

Partial fine-tuning is an adaptation strategy in which only selected portions of the pretrained backbone are made trainable. Earlier convolutional layers may remain frozen while deeper stages and the prediction head are optimized. This approach preserves broadly transferable visual features while allowing higher-level representations to specialize, providing a useful balance between learning flexibility and generalization.

Full fine-tuning allows all trainable parameters of the pretrained network to be updated during target-domain training. This strategy provides greater representational flexibility because every convolutional stage can adapt to the new data distribution. However, it generally requires more computational resources and careful regularization, particularly when the target dataset is relatively small or contains limited visual diversity.

The choice between partial and full fine-tuning depends on dataset size, domain similarity, model capacity, and application requirements. When the target dataset closely resembles the source dataset, modifying only deeper layers may be sufficient. When substantial differences exist in image statistics, sensor characteristics, or visual structures, adapting earlier convolutional layers may become necessary to achieve satisfactory performance.

A common fine-tuning workflow begins by replacing the original classification head with a prediction head designed for the target task. The newly initialized head may initially be trained while the pretrained backbone remains frozen. Once the prediction head has acquired a reasonable mapping between existing features and target outputs, selected backbone layers can be unfrozen to enable joint optimization of representations and predictions.

This staged training strategy can reduce the risk of disrupting pretrained representations during the initial optimization period. A randomly initialized prediction head may generate unstable gradients before learning meaningful decision boundaries. Training the head independently can establish a more stable starting point, although the effectiveness of this procedure depends on the architecture, initialization method, and target dataset.

Learning rate selection is one of the most important considerations in fine-tuning. Pretrained parameters already contain useful visual information, and excessively large updates may destroy valuable representations. Fine-tuning therefore commonly uses smaller learning rates for pretrained backbone parameters than those used for newly initialized prediction layers, allowing existing knowledge to be modified gradually rather than abruptly replaced.

Discriminative learning rates extend this principle by assigning different learning rates to different network stages. Earlier convolutional layers may receive smaller learning rates, while deeper layers and prediction heads receive progressively larger values. This configuration reflects the assumption that low-level visual features require less modification than task-specific representations, although the assumption should be validated for each target domain.

Learning rate scheduling can further improve fine-tuning stability by controlling the magnitude of parameter updates throughout training. Warmup, cosine annealing, step decay, and validation-based scheduling are commonly used approaches. An appropriate schedule allows the network to adapt without excessive early parameter changes and supports more refined optimization as training approaches convergence.

Progressive unfreezing provides another mechanism for controlling the adaptation process. Instead of making the entire backbone trainable immediately, additional network stages are gradually unfrozen during training. This approach enables engineers to monitor the effect of increasing representational flexibility and determine whether modifying earlier layers produces meaningful improvements in validation performance.

Fine-tuning requires careful configuration of normalization layers, particularly batch normalization. These layers contain learnable affine parameters and running statistics that influence feature distributions. When target-domain images differ substantially from source-domain images, updating normalization statistics may improve adaptation. However, small training batches can produce unreliable statistics and negatively affect model stability.

The behavior of batch normalization should therefore be determined independently of the general parameter freezing strategy. Engineers may preserve pretrained running statistics, update them using representative target-domain data, or selectively train normalization parameters. The appropriate configuration depends on batch size, domain shift, network architecture, and the statistical properties of the target dataset.

Fine-tuning also requires attention to catastrophic forgetting, which describes the degradation of previously acquired capabilities when a neural network is optimized for new objectives. Although preserving performance on the original source task is not always necessary, excessive modification of pretrained parameters can eliminate useful visual representations and reduce generalization beyond the target training examples.

Regularization techniques can help prevent excessive adaptation during fine-tuning. Weight decay, dropout, label smoothing, data augmentation, and early stopping are commonly employed to improve generalization. Additional approaches may explicitly constrain pretrained parameters to remain close to their original values, reducing unnecessary changes while permitting adaptation to important target-domain characteristics.

Data augmentation is particularly valuable when fine-tuning CNNs on limited datasets. Transformations such as cropping, horizontal flipping, rotation, brightness adjustment, and contrast modification can expose the network to a broader range of visual conditions. However, augmentation policies must preserve the semantic meaning of target labels and remain consistent with the physical characteristics of the intended application.

The computational requirements of fine-tuning are generally greater than those of fixed feature extraction. Trainable backbone layers require gradient computation, intermediate activation storage, and optimizer state management. Full fine-tuning can therefore increase GPU memory consumption and training time substantially, particularly when using high-resolution images, large batch sizes, or deep convolutional architectures.

Mixed precision training can help reduce the computational and memory requirements associated with fine-tuning. By using lower-precision numerical representations for suitable operations while maintaining appropriate numerical stability, modern accelerators can execute training more efficiently. Gradient accumulation may also support larger effective batch sizes when available GPU memory limits the number of images processed simultaneously.

Fine-tuning is supported by major deep learning frameworks, including PyTorch and TensorFlow. In PyTorch, selected backbone parameters can be made trainable by enabling gradient computation and including them in optimizer parameter groups. In TensorFlow and Keras, layer trainability can be modified before recompiling the model to ensure that the training procedure reflects the updated configuration.

When previously frozen layers become trainable, the optimizer configuration must be updated accordingly. Newly unfrozen parameters may require additional optimizer state and different learning rates from those assigned to existing trainable components. Engineers must also consider whether existing optimizer states and learning rate schedules should be preserved or reinitialized when transitioning between training stages.

Fine-tuning is particularly important when a fixed feature extractor cannot adequately represent target-domain characteristics. For example, a CNN pretrained on natural images may recognize general edges and textures but fail to distinguish subtle manufacturing defects. Updating selected convolutional layers can improve sensitivity to surface irregularities, material properties, geometric deviations, and other application-specific visual evidence.

In medical imaging, fine-tuning can adapt pretrained CNN representations to anatomical structures, specialized imaging modalities, and subtle pathological characteristics. In robotic perception, it can improve recognition under changing viewpoints, illumination conditions, motion blur, and environmental variations. These applications demonstrate how reusable visual knowledge can be specialized for operational conditions that differ from the original pretraining environment.

Fine-tuning is not limited to image classification. Pretrained CNN backbones can also be adapted within object detection, semantic segmentation, instance segmentation, and visual regression architectures. In these applications, the backbone and task-specific components may be optimized jointly, allowing feature representations to become more suitable for object localization, pixel-level prediction, or continuous value estimation.

The effectiveness of fine-tuning should be evaluated through controlled comparisons with fixed feature extraction and training from scratch. Consistent dataset partitions, evaluation metrics, preprocessing procedures, and clearly defined computational budgets are necessary for meaningful comparisons. Such experiments reveal whether adapting pretrained representations provides sufficient performance improvements to justify the additional training complexity.

Validation monitoring is essential because improved training performance does not necessarily indicate improved generalization. A fine-tuned network may achieve very low training loss while becoming increasingly specialized to the available training examples. Monitoring validation loss, task-specific evaluation metrics, and performance differences between training and validation datasets helps identify overfitting and determine appropriate stopping conditions.

Checkpoint management supports reliable fine-tuning workflows by preserving model parameters at different stages of adaptation. Saving the best-performing validation checkpoint, the final training checkpoint, and relevant optimizer states enables reproducibility and recovery from unsuccessful experiments. Recording the original pretrained checkpoint and layer trainability configuration also helps establish the relationship between pretraining and subsequent adaptation.

Fine-tuning mode ultimately represents a flexible transfer learning approach that transforms previously acquired visual representations into application-specific perception capabilities. Its effectiveness depends on maintaining an appropriate balance between knowledge preservation and representational adaptation. Careful control of trainable layers, learning rates, regularization, computational resources, and validation procedures enables pretrained CNNs to achieve reliable performance across diverse computer vision applications.

미세 조정 모드(Fine-Tuning Mode)는 사전 학습된 합성곱 신경망(Pretrained Convolutional Neural Network, CNN)의 기존 학습 매개변수(Parameter) 중 일부 또는 전체를 갱신하여 새로운 대상 작업(Target Task)에 적응시키는 전이 학습 전략(Transfer Learning Strategy)이다. 백본을 고정된 표현 생성기(Fixed Representation Generator)로 유지하는 특징 추출기 모드(Feature Extractor Mode)와 달리, 미세 조정은 대상 데이터셋(Target Dataset)의 특성과 요구사항에 따라 내부 특징 표현(Internal Feature Representation)이 변화할 수 있도록 한다.

미세 조정의 근본적인 목표는 사전 학습(Pretraining) 과정에서 획득한 유용한 지식을 보존하면서 대상 응용 분야(Target Application)에 충분히 부합하지 않는 표현을 수정하는 것이다. 사전 학습된 CNN은 이미 다양한 시각 구조(Visual Structure)를 인식할 수 있는 필터(Filter)를 포함하고 있다. 미세 조정은 경사 기반 최적화(Gradient-Based Optimization)를 통해 이러한 필터를 조정함으로써 신경망이 관련된 대상 도메인 특성(Target-Domain Characteristic)에 더욱 민감하게 반응하도록 한다.

미세 조정은 무작위로 초기화된 신경망(Randomly Initialized Network)이 아니라 사전 학습된 백본(Pretrained Backbone)에서 시작한다. 초기 매개변수(Initial Parameter)는 모델의 매개변수 공간(Parameter Space) 내부에서 구조화된 출발점을 제공하여 기본적인 시각 패턴(Visual Pattern)을 다시 발견해야 하는 필요성을 감소시킨다. 이후 학습 과정에서 대상 도메인 손실 함수(Target-Domain Loss Function)는 기존 표현과 새롭게 도입된 예측 구성 요소(Prediction Component)의 적응을 유도하는 기울기(Gradient)를 생성한다.

CNN 표현의 계층적 구성(Hierarchical Organization)은 미세 조정에서 중요한 역할을 한다. 초기 합성곱 계층(Early Convolutional Layer)은 일반적으로 에지(Edge), 색상 전이(Color Transition), 질감(Texture)과 같은 기본적인 시각 특성을 포착하는 반면, 심층 계층(Deep Layer)은 점차 복잡하고 작업 특화된 패턴(Task-Specific Pattern)을 인코딩한다. 따라서 원천 도메인(Source Domain)과 대상 도메인(Target Domain) 사이의 관계에 따라 서로 다른 신경망 스테이지(Network Stage)에 상이한 수준의 적응(Adaptation)이 필요할 수 있다.

부분 미세 조정(Partial Fine-Tuning)은 사전 학습된 백본에서 선택된 일부 영역만 학습 가능한 상태(Trainable State)로 전환하는 적응 전략(Adaptation Strategy)이다. 초기 합성곱 계층은 동결된 상태(Frozen State)로 유지하면서 심층 스테이지와 예측 헤드(Prediction Head)를 최적화할 수 있다. 이러한 접근 방식은 폭넓게 전이 가능한 시각 특징(Transferable Visual Feature)을 보존하면서 고수준 표현(High-Level Representation)이 대상 작업에 특화되도록 하여 학습 유연성(Learning Flexibility)과 일반화(Generalization) 사이의 유용한 균형을 제공한다.

전체 미세 조정(Full Fine-Tuning)은 대상 도메인 학습(Target-Domain Training) 과정에서 사전 학습된 신경망의 모든 학습 가능한 매개변수(Trainable Parameter)를 갱신할 수 있도록 한다. 이러한 전략은 모든 합성곱 스테이지(Convolutional Stage)가 새로운 데이터 분포(Data Distribution)에 적응할 수 있기 때문에 더욱 높은 표현 유연성(Representational Flexibility)을 제공한다. 그러나 일반적으로 더 많은 계산 자원(Computational Resource)과 신중한 정규화(Regularization)가 필요하며, 특히 대상 데이터셋의 규모가 상대적으로 작거나 시각적 다양성(Visual Diversity)이 제한적인 경우 이러한 요구사항이 더욱 중요해진다.

부분 미세 조정과 전체 미세 조정 사이의 선택은 데이터셋 규모(Dataset Size), 도메인 유사성(Domain Similarity), 모델 용량(Model Capacity), 응용 분야 요구사항(Application Requirement)에 따라 달라진다. 대상 데이터셋이 원천 데이터셋(Source Dataset)과 매우 유사한 경우에는 심층 계층만 수정하는 것으로 충분할 수 있다. 이미지 통계량(Image Statistics), 센서 특성(Sensor Characteristic), 시각 구조에서 상당한 차이가 존재하는 경우에는 만족스러운 성능을 달성하기 위해 초기 합성곱 계층까지 적응시키는 것이 필요할 수 있다.

일반적인 미세 조정 작업 흐름(Fine-Tuning Workflow)은 기존 분류 헤드(Classification Head)를 대상 작업에 맞게 설계된 예측 헤드로 교체하는 과정에서 시작한다. 새롭게 초기화된 헤드(Newly Initialized Head)는 초기에 사전 학습된 백본을 동결된 상태로 유지하면서 학습할 수 있다. 예측 헤드가 기존 특징과 대상 출력(Target Output) 사이의 적절한 매핑(Mapping)을 획득하면, 선택된 백본 계층의 동결을 해제(Unfreezing)하여 표현과 예측에 대한 공동 최적화(Joint Optimization)를 수행할 수 있다.

이러한 단계적 학습 전략(Staged Training Strategy)은 초기 최적화 기간(Initial Optimization Period)에 사전 학습된 표현이 손상될 위험을 감소시킬 수 있다. 무작위로 초기화된 예측 헤드(Randomly Initialized Prediction Head)는 의미 있는 결정 경계(Decision Boundary)를 학습하기 전에 불안정한 기울기(Unstable Gradient)를 생성할 수 있다. 예측 헤드를 독립적으로 학습시키면 더욱 안정적인 출발점을 확립할 수 있지만, 이러한 절차의 효과는 아키텍처(Architecture), 초기화 방법(Initialization Method), 대상 데이터셋에 따라 달라진다.

학습률 선택(Learning Rate Selection)은 미세 조정에서 가장 중요한 고려사항 중 하나이다. 사전 학습된 매개변수는 이미 유용한 시각 정보를 포함하고 있으며, 지나치게 큰 매개변수 갱신(Parameter Update)은 가치 있는 표현을 손상시킬 수 있다. 따라서 미세 조정에서는 일반적으로 새롭게 초기화된 예측 계층(Prediction Layer)에 적용하는 학습률보다 사전 학습된 백본 매개변수에 더 작은 학습률(Learning Rate)을 적용한다. 이를 통해 기존 지식이 급격하게 대체되는 대신 점진적으로 수정될 수 있도록 한다.

차등 학습률(Discriminative Learning Rate)은 서로 다른 신경망 스테이지에 상이한 학습률을 할당함으로써 이러한 원리를 확장한다. 초기 합성곱 계층에는 더 작은 학습률을 적용하고, 심층 계층과 예측 헤드에는 점차 큰 학습률을 적용할 수 있다. 이러한 구성은 저수준 시각 특징(Low-Level Visual Feature)이 작업 특화 표현(Task-Specific Representation)보다 적은 수정만 필요하다는 가정을 반영하지만, 이러한 가정은 각각의 대상 도메인에 대해 검증되어야 한다.

학습률 스케줄링(Learning Rate Scheduling)은 전체 학습 과정에서 매개변수 갱신의 크기를 제어함으로써 미세 조정의 안정성(Fine-Tuning Stability)을 더욱 향상시킬 수 있다. 학습률 준비 단계(Warmup), 코사인 어닐링(Cosine Annealing), 단계적 감소(Step Decay), 검증 기반 스케줄링(Validation-Based Scheduling)은 일반적으로 사용되는 접근 방식이다. 적절한 학습률 스케줄(Learning Rate Schedule)은 신경망이 초기 매개변수의 과도한 변경 없이 적응하도록 하며, 학습이 수렴(Convergence)에 가까워짐에 따라 더욱 정교한 최적화를 지원한다.

점진적 동결 해제(Progressive Unfreezing)는 적응 과정(Adaptation Process)을 제어하기 위한 또 다른 메커니즘이다. 전체 백본을 즉시 학습 가능한 상태로 전환하는 대신, 학습 과정에서 추가적인 신경망 스테이지의 동결을 점진적으로 해제한다. 이러한 접근 방식은 엔지니어가 표현 유연성의 증가에 따른 효과를 모니터링(Monitoring)하고, 초기 계층을 수정하는 것이 검증 성능(Validation Performance)에서 의미 있는 개선을 제공하는지 판단할 수 있도록 한다.

미세 조정에서는 정규화 계층(Normalization Layer), 특히 배치 정규화(Batch Normalization)를 신중하게 구성해야 한다. 이러한 계층은 특징 분포(Feature Distribution)에 영향을 미치는 학습 가능한 아핀 매개변수(Learnable Affine Parameter)와 누적 통계량(Running Statistics)을 포함한다. 대상 도메인 이미지가 원천 도메인 이미지와 상당히 다른 경우에는 정규화 통계량(Normalization Statistics)을 갱신함으로써 적응 성능을 향상시킬 수 있다. 그러나 작은 학습 배치(Training Batch)는 신뢰성이 낮은 통계량을 생성하여 모델 안정성(Model Stability)에 부정적인 영향을 미칠 수 있다.

따라서 배치 정규화의 동작 방식(Batch Normalization Behavior)은 일반적인 매개변수 동결 전략(Parameter Freezing Strategy)과 독립적으로 결정해야 한다. 엔지니어는 사전 학습된 누적 통계량(Pretrained Running Statistics)을 보존하거나, 대표성 있는 대상 도메인 데이터(Representative Target-Domain Data)를 사용하여 이를 갱신하거나, 정규화 매개변수(Normalization Parameter)를 선택적으로 학습시킬 수 있다. 적절한 구성은 배치 크기(Batch Size), 도메인 이동(Domain Shift), 신경망 아키텍처(Neural Network Architecture), 대상 데이터셋의 통계적 특성(Statistical Property)에 따라 달라진다.

미세 조정에서는 파국적 망각(Catastrophic Forgetting)에도 주의를 기울여야 한다. 이는 신경망이 새로운 목표(New Objective)에 맞게 최적화되는 과정에서 이전에 획득한 능력(Previously Acquired Capability)이 저하되는 현상을 의미한다. 기존 원천 작업(Source Task)의 성능을 보존하는 것이 항상 필요한 것은 아니지만, 사전 학습된 매개변수를 과도하게 수정하면 유용한 시각적 표현이 제거되고 대상 학습 표본(Target Training Sample)을 넘어서는 일반화 성능(Generalization Performance)이 감소할 수 있다.

정규화 기법(Regularization Technique)은 미세 조정 과정에서 과도한 적응(Excessive Adaptation)을 방지하는 데 도움을 줄 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 레이블 평활화(Label Smoothing), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)는 일반화 성능을 향상시키기 위해 일반적으로 사용된다. 추가적인 접근 방식에서는 사전 학습된 매개변수가 기존 값(Original Value)에 가깝게 유지되도록 명시적으로 제약을 적용하여 중요한 대상 도메인 특성에 대한 적응을 허용하면서 불필요한 변경을 감소시킬 수 있다.

데이터 증강은 제한된 데이터셋에서 CNN을 미세 조정할 때 특히 가치가 있다. 이미지 자르기(Cropping), 수평 반전(Horizontal Flipping), 회전(Rotation), 밝기 조정(Brightness Adjustment), 대비 수정(Contrast Modification)과 같은 변환(Transformation)은 신경망이 더욱 다양한 시각 조건(Visual Condition)을 경험하도록 할 수 있다. 그러나 데이터 증강 정책(Augmentation Policy)은 대상 레이블(Target Label)의 의미론적 의미(Semantic Meaning)를 보존하고, 의도된 응용 분야의 물리적 특성(Physical Characteristic)과 일관성을 유지해야 한다.

미세 조정의 계산 요구사항(Computational Requirement)은 일반적으로 고정 특징 추출(Fixed Feature Extraction)보다 크다. 학습 가능한 백본 계층(Trainable Backbone Layer)은 기울기 계산(Gradient Computation), 중간 활성화 저장(Intermediate Activation Storage), 최적화 알고리즘 상태 관리(Optimizer State Management)를 필요로 한다. 따라서 전체 미세 조정은 GPU 메모리 소비량(GPU Memory Consumption)과 학습 시간(Training Time)을 상당히 증가시킬 수 있으며, 특히 고해상도 이미지(High-Resolution Image), 큰 배치 크기(Large Batch Size), 심층 합성곱 아키텍처(Deep Convolutional Architecture)를 사용하는 경우 이러한 요구량이 더욱 증가한다.

혼합 정밀도 학습(Mixed Precision Training)은 미세 조정과 관련된 계산 및 메모리 요구사항(Memory Requirement)을 감소시키는 데 도움을 줄 수 있다. 적절한 수치적 안정성(Numerical Stability)을 유지하면서 적합한 연산에 낮은 정밀도의 수치 표현(Lower-Precision Numerical Representation)을 사용함으로써 최신 가속기(Modern Accelerator)는 학습을 더욱 효율적으로 수행할 수 있다. 또한 기울기 누적(Gradient Accumulation)은 사용 가능한 GPU 메모리로 인해 동시에 처리할 수 있는 이미지 수가 제한될 때 더 큰 유효 배치 크기(Effective Batch Size)를 지원할 수 있다.

미세 조정은 PyTorch와 TensorFlow를 포함한 주요 딥러닝 프레임워크(Deep Learning Framework)에서 지원된다. PyTorch에서는 기울기 계산을 활성화하고 선택된 백본 매개변수를 최적화 알고리즘의 매개변수 그룹(Optimizer Parameter Group)에 포함함으로써 학습 가능한 상태로 전환할 수 있다. TensorFlow와 Keras에서는 모델을 다시 컴파일(Recompile)하기 전에 계층의 학습 가능 여부(Layer Trainability)를 수정하여 학습 절차(Training Procedure)가 갱신된 구성(Updated Configuration)을 반영하도록 할 수 있다.

이전에 동결되었던 계층이 학습 가능한 상태로 전환되면 최적화 알고리즘 구성(Optimizer Configuration)도 이에 맞게 갱신해야 한다. 새롭게 동결이 해제된 매개변수(Newly Unfrozen Parameter)는 추가적인 최적화 알고리즘 상태(Optimizer State)와 기존 학습 가능 구성 요소에 할당된 것과 다른 학습률을 필요로 할 수 있다. 또한 엔지니어는 학습 단계(Training Stage) 사이에서 전환할 때 기존 최적화 알고리즘 상태와 학습률 스케줄을 보존할 것인지 또는 재초기화(Reinitialization)할 것인지 고려해야 한다.

미세 조정은 고정 특징 추출기(Fixed Feature Extractor)가 대상 도메인의 특성을 충분히 표현하지 못하는 경우에 특히 중요하다. 예를 들어, 자연 이미지(Natural Image)에서 사전 학습된 CNN은 일반적인 에지와 질감을 인식할 수 있지만 미세한 제조 결함(Subtle Manufacturing Defect)을 구분하지 못할 수 있다. 선택된 합성곱 계층을 갱신하면 표면 불규칙성(Surface Irregularity), 재료 특성(Material Property), 기하학적 편차(Geometric Deviation), 기타 응용 분야 특화 시각적 증거(Application-Specific Visual Evidence)에 대한 민감도(Sensitivity)를 향상시킬 수 있다.

의료 영상(Medical Imaging)에서 미세 조정은 사전 학습된 CNN 표현을 해부학적 구조(Anatomical Structure), 특수 영상 모달리티(Specialized Imaging Modality), 미세한 병리학적 특성(Subtle Pathological Characteristic)에 적응시킬 수 있다. 로봇 지각(Robotic Perception)에서는 변화하는 관측 시점(Viewpoint), 조명 조건(Illumination Condition), 움직임 흐림(Motion Blur), 환경 변화(Environmental Variation)에서의 인식 성능을 향상시킬 수 있다. 이러한 응용 분야는 재사용 가능한 시각적 지식(Reusable Visual Knowledge)이 기존 사전 학습 환경(Pretraining Environment)과 다른 운영 조건(Operational Condition)에 맞게 어떻게 특화될 수 있는지를 보여준다.

미세 조정은 이미지 분류(Image Classification)에만 국한되지 않는다. 사전 학습된 CNN 백본은 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 인스턴스 분할(Instance Segmentation), 시각적 회귀(Visual Regression) 아키텍처 내부에서도 적응될 수 있다. 이러한 응용 분야에서는 백본과 작업 특화 구성 요소(Task-Specific Component)를 공동으로 최적화하여 특징 표현이 객체 위치 추정(Object Localization), 픽셀 수준 예측(Pixel-Level Prediction), 연속값 추정(Continuous Value Estimation)에 더욱 적합하도록 할 수 있다.

미세 조정의 효과는 고정 특징 추출 및 처음부터 학습하는 방식(Training from Scratch)과의 통제된 비교 실험(Controlled Comparison)을 통해 평가해야 한다. 의미 있는 비교를 위해서는 일관된 데이터셋 분할(Dataset Partition), 평가 지표(Evaluation Metric), 전처리 절차(Preprocessing Procedure), 명확하게 정의된 계산 예산(Computational Budget)이 필요하다. 이러한 실험은 사전 학습된 표현을 적응시키는 것이 추가적인 학습 복잡도(Training Complexity)를 정당화할 수 있을 만큼 충분한 성능 개선(Performance Improvement)을 제공하는지 보여준다.

검증 모니터링(Validation Monitoring)은 학습 성능(Training Performance)의 향상이 반드시 일반화 성능의 향상을 의미하지 않기 때문에 필수적이다. 미세 조정된 신경망(Fine-Tuned Network)은 사용 가능한 학습 표본에 점차 과도하게 특화되면서 매우 낮은 학습 손실(Training Loss)을 달성할 수 있다. 검증 손실(Validation Loss), 작업 특화 평가 지표(Task-Specific Evaluation Metric), 학습 데이터셋(Training Dataset)과 검증 데이터셋(Validation Dataset) 사이의 성능 차이를 모니터링하면 과적합(Overfitting)을 식별하고 적절한 학습 종료 조건(Stopping Condition)을 결정하는 데 도움이 된다.

체크포인트 관리(Checkpoint Management)는 서로 다른 적응 단계에서 모델 매개변수(Model Parameter)를 보존함으로써 신뢰성 있는 미세 조정 작업 흐름을 지원한다. 검증 성능이 가장 우수한 체크포인트(Best-Performing Validation Checkpoint), 최종 학습 체크포인트(Final Training Checkpoint), 관련 최적화 알고리즘 상태를 저장하면 재현성(Reproducibility)을 확보하고 실패한 실험으로부터 복구(Recovery)할 수 있다. 또한 기존 사전 학습 체크포인트(Original Pretrained Checkpoint)와 계층 학습 가능 여부 구성(Layer Trainability Configuration)을 기록하면 사전 학습과 이후 적응 과정 사이의 관계를 명확하게 확립하는 데 도움이 된다.

미세 조정 모드는 궁극적으로 이전에 획득한 시각적 표현을 응용 분야 특화 지각 능력(Application-Specific Perception Capability)으로 변환하는 유연한 전이 학습 접근 방식(Flexible Transfer Learning Approach)을 대표한다. 이러한 접근 방식의 효과는 지식 보존(Knowledge Preservation)과 표현 적응(Representational Adaptation) 사이에서 적절한 균형을 유지하는 데 달려 있다. 학습 가능한 계층(Trainable Layer), 학습률, 정규화, 계산 자원, 검증 절차(Validation Procedure)를 신중하게 제어함으로써 사전 학습된 CNN은 다양한 컴퓨터 비전 응용 분야(Computer Vision Application)에서 신뢰성 있는 성능(Reliable Performance)을 달성할 수 있다.

## 08.04 Freezing and Unfreezing Layers [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Freezing and unfreezing layers are fundamental techniques in transfer learning that control which parts of a pretrained convolutional neural network (CNN) can be modified during target-domain training. Freezing prevents selected network parameters from being updated, preserving previously acquired visual representations. Unfreezing restores their trainability, allowing the network to adapt its internal features to the characteristics of a new dataset and application.

The primary purpose of freezing layers is to preserve useful knowledge acquired during pretraining while reducing the complexity of target-domain optimization. A pretrained CNN may contain millions of parameters that already encode meaningful visual structures. Updating all these parameters is not always necessary, particularly when the target dataset is small or closely resembles the original training domain.

The hierarchical structure of CNNs provides a natural basis for deciding which layers should remain frozen. Early convolutional layers generally learn low-level features such as edges, color transitions, gradients, and basic textures. These features are broadly useful across many visual recognition tasks, making early layers strong candidates for freezing during the initial stages of transfer learning.

Intermediate layers combine low-level patterns into more complex structures, including corners, curves, repeated textures, and object components. Their representations are often transferable but may require some adaptation when the target application contains different visual characteristics. Consequently, intermediate layers can be selectively unfrozen when the existing representations do not adequately capture the target-domain information.

Deep convolutional layers generally encode more abstract and task-dependent representations. Their features may reflect object categories, semantic structures, and complex combinations of visual patterns learned during source-domain training. Because these representations are often more specialized, deeper layers are frequently unfrozen before earlier layers when adapting a pretrained CNN to a new task.

Freezing a layer means preventing its trainable parameters from receiving optimization updates. In gradient-based training, this is commonly implemented by disabling gradient computation for the selected parameters. The layer still participates in forward propagation and produces feature maps, but its weights remain unchanged throughout the optimization process.

It is important to distinguish between parameter freezing and disabling a layer\'s computation. A frozen convolutional layer continues to process input tensors and contributes to the final prediction. Freezing only controls whether its parameters are modified through gradient-based optimization. This distinction allows pretrained features to remain available without requiring the computational overhead of updating every network layer.

In PyTorch, parameter freezing is commonly implemented by setting the requires_grad attribute of selected parameters to False. These parameters are then excluded from gradient-based optimization, while the remaining trainable parameters continue to receive updates. The optimizer should be configured to include only the parameters intended for training, ensuring that the optimization procedure matches the selected freezing strategy.

TensorFlow and Keras provide a corresponding mechanism through the trainable property of individual layers or model components. Setting a layer\'s trainable property to False prevents its trainable weights from being updated during model training. When trainability settings are changed, the model generally needs to be recompiled so that the training configuration reflects the updated parameter selection.

The simplest transfer learning configuration freezes the entire pretrained backbone and trains only a newly initialized classification head. This approach is commonly known as feature extractor mode. It is particularly useful when the target dataset is limited and the source-domain representations already provide sufficient information for distinguishing the target categories.

Partial freezing provides a more flexible alternative. Instead of freezing the entire backbone, selected early or intermediate stages remain fixed while deeper stages become trainable. This configuration allows the network to preserve general visual representations while adapting more specialized features to the target application. It is often an effective compromise between computational efficiency and representational flexibility.

Full unfreezing makes all eligible backbone parameters trainable. This approach is generally used when the target domain differs substantially from the source domain or when sufficient target-domain training data is available. Although full unfreezing provides the greatest adaptation flexibility, it also increases computational requirements and the risk of overfitting or damaging useful pretrained representations.

Progressive unfreezing is a training strategy in which network layers are gradually made trainable rather than being unfrozen simultaneously. Training may initially begin with a frozen backbone and a trainable classification head. After the head has learned a reasonable mapping from pretrained features to target outputs, deeper backbone stages are progressively unfrozen to enable further adaptation.

The main advantage of progressive unfreezing is that it reduces the risk of destabilizing pretrained representations during early optimization. A newly initialized prediction head may initially produce gradients that are poorly aligned with the useful features learned during pretraining. Allowing the head to stabilize before modifying the backbone can create a more controlled transition toward joint optimization.

The learning rate should generally reflect the degree of adaptation expected from each trainable network stage. Newly initialized classification layers often require relatively larger learning rates because their parameters have not yet acquired task-specific knowledge. Previously pretrained convolutional layers generally benefit from smaller learning rates to avoid excessive changes to their existing representations.

Layer-wise learning rates can be used when multiple backbone stages are unfrozen. Deeper layers may receive larger learning rates because their representations are more task-dependent, while earlier layers receive smaller values because their low-level features are often broadly reusable. This strategy is commonly referred to as discriminative fine-tuning and provides more precise control over parameter adaptation.

Freezing and unfreezing must also be coordinated with normalization layers. Batch normalization contains trainable scale and bias parameters as well as running estimates of activation statistics. Even when its trainable parameters are frozen, running statistics may continue to change if the layer operates in training mode. This behavior can unintentionally alter the pretrained feature distribution.

For a strictly frozen backbone, batch normalization layers are commonly maintained in evaluation mode so that their pretrained running statistics remain unchanged. When the target domain has substantially different activation distributions, updating these statistics may improve adaptation. However, small batch sizes can produce unreliable estimates, making normalization behavior an important consideration in transfer learning experiments.

Dropout and other training-dependent operations also require appropriate mode management. A frozen backbone operating in training mode may produce stochastic feature representations because of dropout or other operations. Keeping the backbone in evaluation mode generally provides stable feature extraction, while the newly initialized classification head can remain in training mode to support its own regularization behavior.

The computational benefits of freezing layers depend on the amount of the network that remains fixed. Frozen parameters do not require gradient storage or optimizer state updates, which can reduce GPU memory consumption. Furthermore, when no trainable component depends on gradients through the frozen backbone, backward propagation through that portion of the network can be omitted, reducing training time.

However, freezing layers does not eliminate the cost of forward propagation. Every input image must still pass through the frozen convolutional blocks to generate the features required by downstream trainable layers. Consequently, a deep frozen backbone may still require substantial inference computation even when its training memory requirements are significantly reduced.

Freezing strategies should reflect the size and diversity of the target dataset. When only a small number of labeled images are available, freezing most of the backbone can reduce overfitting by limiting the number of trainable parameters. When a larger and more diverse dataset is available, unfreezing additional layers may enable the network to learn more detailed target-specific representations.

Domain similarity is another important factor. If the target dataset consists of natural images similar to those used during pretraining, early and intermediate representations may remain highly transferable. In contrast, applications involving thermal cameras, industrial sensors, medical imaging, or unusual lighting conditions may require adaptation of earlier convolutional layers because the underlying image statistics differ substantially.

In industrial inspection, freezing and unfreezing strategies can be used to adapt pretrained CNNs to specialized manufacturing environments. A pretrained backbone may already recognize edges, textures, and geometric patterns, but it may not adequately distinguish subtle surface defects or material-specific irregularities. Unfreezing selected deeper layers can improve sensitivity to these characteristics while preserving useful general visual features.

In robotic vision, camera viewpoints, illumination, motion blur, and environmental conditions can change continuously. A frozen backbone may provide a useful initial recognition capability, but additional adaptation may be necessary when the deployed environment differs significantly from the pretraining dataset. Selective unfreezing enables the perception model to become more responsive to the visual characteristics of its operational environment.

A practical freezing strategy should be evaluated through controlled experiments. Engineers can compare a fully frozen backbone, partial unfreezing, progressive unfreezing, and full fine-tuning using consistent data partitions and evaluation metrics. These comparisons help identify whether additional trainable layers produce meaningful improvements or merely increase model complexity and training cost.

Validation performance should guide decisions about when to unfreeze additional layers. If a frozen backbone produces consistently high validation loss or fails to distinguish important target categories, the existing representations may be insufficient. Conversely, if unfreezing layers causes training performance to improve while validation performance deteriorates, the network may be overfitting or experiencing excessive adaptation.

Checkpoint management is important when experimenting with different freezing configurations. The original pretrained weights should be preserved so that unsuccessful adaptation experiments can be restarted from a clean initialization. Intermediate checkpoints should also record which layers were trainable, the learning rates assigned to different parameter groups, and the normalization settings used during training.

The optimizer configuration must be reviewed whenever previously frozen parameters become trainable. Newly unfrozen parameters may not have existing optimizer states, and the optimizer must be configured to include them correctly. Depending on the framework and training procedure, it may be necessary to update optimizer parameter groups or reconstruct the optimizer while preserving the intended learning rate schedule.

Freezing and unfreezing layers ultimately provide a mechanism for controlling the balance between knowledge preservation and target-domain adaptation. Freezing protects useful pretrained representations and reduces optimization complexity, while unfreezing allows the network to acquire more specialized visual knowledge. By selecting appropriate layers, learning rates, normalization behavior, and adaptation schedules, engineers can construct efficient and reliable transfer learning workflows for diverse computer vision applications.

계층 동결 및 동결 해제(Freezing and Unfreezing Layers)는 전이 학습(Transfer Learning)에서 사전 학습된 합성곱 신경망(Pretrained Convolutional Neural Network, CNN)의 어떤 부분을 대상 도메인 학습(Target-Domain Training) 과정에서 수정할 수 있는지 제어하는 핵심 기법이다. 계층 동결(Layer Freezing)은 선택된 신경망 매개변수(Parameter)의 갱신을 방지하여 이전에 획득한 시각적 표현(Visual Representation)을 보존한다. 동결 해제(Unfreezing)는 해당 계층을 다시 학습 가능한 상태로 전환하여 새로운 데이터셋과 응용 분야의 특성에 맞게 신경망 내부 특징을 적응시킬 수 있도록 한다.

계층 동결의 주요 목적은 대상 도메인 최적화(Target-Domain Optimization)의 복잡도를 줄이면서 사전 학습 과정에서 획득한 유용한 지식을 보존하는 것이다. 사전 학습된 CNN은 이미 의미 있는 시각 구조를 인코딩하는 수백만 개의 매개변수를 포함할 수 있다. 특히 대상 데이터셋의 규모가 작거나 기존 학습 도메인과 유사한 경우에는 이러한 모든 매개변수를 갱신할 필요가 없다.

CNN의 계층적 구조(Hierarchical Structure)는 어떤 계층을 동결할지 결정하는 자연스러운 기준을 제공한다. 초기 합성곱 계층(Early Convolutional Layer)은 일반적으로 에지(Edge), 색상 전이(Color Transition), 기울기(Gradient), 기본적인 질감(Texture)과 같은 저수준 특징(Low-Level Feature)을 학습한다. 이러한 특징은 다양한 시각 인식 작업(Visual Recognition Task)에서 폭넓게 유용하므로 전이 학습의 초기 단계에서 동결하기에 적합한 후보가 된다.

중간 계층(Intermediate Layer)은 저수준 패턴을 결합하여 모서리(Corner), 곡선(Curve), 반복적인 질감(Repeated Texture), 객체 구성 요소(Object Component)와 같은 더욱 복잡한 구조를 형성한다. 이러한 표현은 전이 가능한 경우가 많지만 대상 응용 분야에 서로 다른 시각적 특성이 존재하면 일부 적응이 필요할 수 있다. 따라서 기존 표현이 대상 도메인 정보를 충분히 포착하지 못하는 경우 중간 계층의 동결을 선택적으로 해제할 수 있다.

심층 합성곱 계층(Deep Convolutional Layer)은 일반적으로 더욱 추상적이고 작업 의존적인 표현(Task-Dependent Representation)을 인코딩한다. 이러한 특징은 원천 도메인 학습(Source-Domain Training) 과정에서 획득한 객체 범주(Object Category), 의미론적 구조(Semantic Structure), 복잡한 시각 패턴의 조합을 반영할 수 있다. 이러한 표현은 더욱 특화된 경우가 많으므로 새로운 작업에 사전 학습된 CNN을 적응시킬 때 초기 계층보다 심층 계층의 동결을 먼저 해제하는 경우가 많다.

계층을 동결한다는 것은 해당 계층의 학습 가능한 매개변수(Trainable Parameter)가 최적화 갱신을 받지 못하도록 하는 것을 의미한다. 경사 기반 학습(Gradient-Based Training)에서는 일반적으로 선택된 매개변수에 대한 기울기 계산(Gradient Computation)을 비활성화하는 방식으로 구현한다. 해당 계층은 순전파(Forward Propagation)에 계속 참여하여 특징 맵(Feature Map)을 생성하지만, 최적화 과정 전체에서 가중치(Weight)는 변경되지 않는다.

매개변수 동결(Parameter Freezing)과 계층의 연산 자체를 비활성화하는 것은 구분해야 한다. 동결된 합성곱 계층(Frozen Convolutional Layer)도 입력 텐서(Input Tensor)를 계속 처리하고 최종 예측에 기여한다. 동결은 경사 기반 최적화를 통해 해당 매개변수가 수정되는지 여부만 제어한다. 이러한 구분을 통해 모든 신경망 계층을 갱신하는 계산 오버헤드(Computational Overhead) 없이도 사전 학습된 특징을 계속 활용할 수 있다.

PyTorch에서는 일반적으로 선택된 매개변수의 \`requires_grad\` 속성을 \`False\`로 설정하여 계층 동결을 구현한다. 이러한 매개변수는 기울기 기반 최적화에서 제외되며, 나머지 학습 가능한 매개변수만 계속 갱신된다. 최적화 알고리즘(Optimizer)은 학습 대상으로 지정된 매개변수만 포함하도록 구성해야 하며, 이를 통해 최적화 절차(Optimization Procedure)가 선택된 동결 전략(Freezing Strategy)과 일치하도록 해야 한다.

TensorFlow와 Keras는 개별 계층 또는 모델 구성 요소의 \`trainable\` 속성을 통해 이에 대응하는 기능을 제공한다. 계층의 \`trainable\` 속성을 \`False\`로 설정하면 모델 학습 과정에서 해당 계층의 학습 가능한 가중치가 갱신되지 않는다. 학습 가능 여부 설정(Trainability Setting)을 변경한 경우에는 일반적으로 변경된 매개변수 선택이 학습 구성(Training Configuration)에 반영되도록 모델을 다시 컴파일(Recompile)해야 한다.

가장 단순한 전이 학습 구성(Transfer Learning Configuration)은 사전 학습된 백본 전체를 동결하고 새롭게 초기화된 분류 헤드(Classification Head)만 학습하는 것이다. 이러한 접근 방식은 일반적으로 특징 추출기 모드(Feature Extractor Mode)라고 한다. 대상 데이터셋의 규모가 제한적이고 원천 도메인 표현(Source-Domain Representation)이 대상 범주를 구분하기에 충분한 정보를 제공하는 경우에 특히 유용하다.

부분 동결(Partial Freezing)은 더욱 유연한 대안을 제공한다. 백본 전체를 동결하는 대신 초기 또는 중간 스테이지(Intermediate Stage)를 고정된 상태로 유지하면서 심층 스테이지는 학습 가능한 상태로 전환한다. 이러한 구성은 신경망이 일반적인 시각 표현(General Visual Representation)을 보존하면서 더욱 특화된 특징을 대상 응용 분야에 적응시킬 수 있도록 한다. 이는 계산 효율성(Computational Efficiency)과 표현 유연성(Representational Flexibility) 사이에서 효과적인 절충안이 되는 경우가 많다.

전체 동결 해제(Full Unfreezing)는 백본의 모든 학습 가능한 매개변수를 학습 가능한 상태로 전환한다. 이러한 접근 방식은 대상 도메인이 원천 도메인과 상당히 다르거나 충분한 대상 도메인 학습 데이터(Target-Domain Training Data)를 확보한 경우에 일반적으로 사용된다. 전체 동결 해제는 가장 높은 적응 유연성(Adaptation Flexibility)을 제공하지만 계산 요구사항(Computational Requirement)을 증가시키며, 과적합(Overfitting)이나 유용한 사전 학습 표현의 손상 위험도 높인다.

점진적 동결 해제(Progressive Unfreezing)는 신경망 계층을 동시에 모두 동결 해제하는 대신 점진적으로 학습 가능한 상태로 전환하는 학습 전략(Training Strategy)이다. 학습은 처음에 백본을 동결하고 분류 헤드만 학습하는 방식으로 시작할 수 있다. 분류 헤드가 사전 학습된 특징과 대상 출력(Target Output) 사이의 합리적인 매핑을 학습한 후, 추가적인 적응을 위해 심층 백본 스테이지의 동결을 점진적으로 해제할 수 있다.

점진적 동결 해제의 주요 장점은 초기 최적화 과정에서 사전 학습된 표현이 불안정해질 위험을 감소시킨다는 것이다. 새롭게 초기화된 예측 헤드(Newly Initialized Prediction Head)는 처음에 사전 학습 과정에서 학습된 유용한 특징과 충분히 정렬되지 않은 기울기를 생성할 수 있다. 백본을 수정하기 전에 예측 헤드가 안정화되도록 하면 공동 최적화(Joint Optimization)로 더욱 제어된 전환을 수행할 수 있다.

학습률(Learning Rate)은 각 학습 가능한 신경망 스테이지에서 기대하는 적응 수준을 반영해야 한다. 새롭게 초기화된 분류 계층(Newly Initialized Classification Layer)은 아직 작업 특화 지식(Task-Specific Knowledge)을 획득하지 않았으므로 상대적으로 높은 학습률이 필요한 경우가 많다. 반면 기존에 사전 학습된 합성곱 계층은 기존 표현이 과도하게 변경되는 것을 방지하기 위해 일반적으로 더 낮은 학습률을 사용하는 것이 유리하다.

여러 백본 스테이지의 동결을 해제하는 경우 계층별 학습률(Layer-Wise Learning Rate)을 사용할 수 있다. 심층 계층은 작업 의존성이 높은 표현을 포함하므로 더 높은 학습률을 적용할 수 있으며, 초기 계층은 저수준 특징이 폭넓게 재사용되는 경우가 많으므로 더 낮은 학습률을 적용할 수 있다. 이러한 전략은 일반적으로 차등 미세 조정(Discriminative Fine-Tuning)이라고 하며, 매개변수 적응(Parameter Adaptation)을 더욱 정밀하게 제어할 수 있도록 한다.

계층 동결 및 동결 해제는 정규화 계층(Normalization Layer)과도 연계하여 관리해야 한다. 배치 정규화(Batch Normalization)는 학습 가능한 스케일 및 편향 매개변수(Scale and Bias Parameter)뿐만 아니라 활성화 통계량(Activation Statistics)에 대한 누적 추정값(Running Estimate)도 포함한다. 학습 가능한 매개변수가 동결되어 있더라도 해당 계층이 학습 모드(Training Mode)로 동작하면 누적 통계량이 계속 변경될 수 있다. 이러한 동작은 의도하지 않게 사전 학습된 특징 분포(Pretrained Feature Distribution)를 변경할 수 있다.

엄격하게 동결된 백본(Strictly Frozen Backbone)의 경우 사전 학습된 누적 통계량을 변경하지 않도록 배치 정규화 계층을 일반적으로 평가 모드(Evaluation Mode)로 유지한다. 대상 도메인이 상당히 다른 활성화 분포(Activation Distribution)를 갖는 경우에는 이러한 통계량을 갱신하는 것이 적응 성능을 향상시킬 수 있다. 그러나 작은 배치 크기(Small Batch Size)는 신뢰성이 낮은 추정값을 생성할 수 있으므로 전이 학습 실험에서 정규화 동작(Normalization Behavior)은 중요한 고려사항이다.

드롭아웃(Dropout)과 기타 학습 의존적 연산(Training-Dependent Operation)도 적절한 모드 관리(Mode Management)가 필요하다. 학습 모드로 동작하는 동결된 백본은 드롭아웃이나 기타 연산으로 인해 확률적 특징 표현(Stochastic Feature Representation)을 생성할 수 있다. 백본을 평가 모드로 유지하면 일반적으로 안정적인 특징 추출이 가능하며, 새롭게 초기화된 분류 헤드는 자체적인 정규화 동작을 지원하기 위해 학습 모드로 유지할 수 있다.

계층 동결의 계산상 이점(Computational Benefit)은 신경망에서 동결된 상태로 유지되는 부분의 크기에 따라 달라진다. 동결된 매개변수는 기울기 저장이나 최적화 알고리즘 상태 갱신(Optimizer State Update)이 필요하지 않으므로 GPU 메모리 소비량(GPU Memory Consumption)을 감소시킬 수 있다. 또한 학습 가능한 구성 요소가 동결된 백본을 통과하는 기울기에 의존하지 않는 경우 해당 신경망 부분의 역전파(Backward Propagation)를 생략할 수 있어 학습 시간을 단축할 수 있다.

그러나 계층 동결이 순전파(Forward Propagation)의 비용까지 제거하는 것은 아니다. 모든 입력 이미지는 하위 학습 가능 계층에 필요한 특징을 생성하기 위해 여전히 동결된 합성곱 블록(Convolutional Block)을 통과해야 한다. 따라서 심층 백본이 동결되어 있더라도 학습 메모리 요구사항은 상당히 감소할 수 있지만 추론 계산량(Inference Computation)은 여전히 클 수 있다.

동결 전략(Freezing Strategy)은 대상 데이터셋의 규모와 다양성을 반영해야 한다. 레이블이 지정된 이미지가 소수만 존재하는 경우 백본 대부분을 동결하면 학습 가능한 매개변수의 수를 제한하여 과적합을 줄일 수 있다. 더 크고 다양한 데이터셋을 사용할 수 있는 경우에는 추가적인 계층의 동결을 해제하여 신경망이 더욱 세밀한 대상 특화 표현(Target-Specific Representation)을 학습하도록 할 수 있다.

도메인 유사성(Domain Similarity)도 중요한 요소이다. 대상 데이터셋이 사전 학습에 사용된 자연 이미지(Natural Image)와 유사하다면 초기 및 중간 표현은 높은 전이 가능성을 유지할 수 있다. 반면 열화상 카메라(Thermal Camera), 산업용 센서(Industrial Sensor), 의료 영상(Medical Imaging), 특수한 조명 조건(Unusual Lighting Condition)을 사용하는 응용 분야에서는 기저 이미지 통계량(Underlying Image Statistics)이 상당히 다르기 때문에 초기 합성곱 계층의 적응이 필요할 수 있다.

산업용 검사(Industrial Inspection)에서는 계층 동결 및 동결 해제 전략을 사용하여 사전 학습된 CNN을 특수한 제조 환경(Specialized Manufacturing Environment)에 적응시킬 수 있다. 사전 학습된 백본은 이미 에지, 질감, 기하학적 패턴을 인식할 수 있지만 미세한 표면 결함(Subtle Surface Defect)이나 재료 특성에 따른 불규칙성(Material-Specific Irregularity)을 충분히 구분하지 못할 수 있다. 선택된 심층 계층의 동결을 해제하면 유용한 일반 시각 특징(General Visual Feature)을 보존하면서 이러한 특성에 대한 민감도를 향상시킬 수 있다.

로봇 비전(Robotic Vision)에서는 카메라 관측 시점(Camera Viewpoint), 조명, 움직임 흐림(Motion Blur), 환경 조건이 지속적으로 변화할 수 있다. 동결된 백본은 유용한 초기 인식 능력을 제공할 수 있지만 실제 배포 환경(Deployment Environment)이 사전 학습 데이터셋과 상당히 다른 경우 추가적인 적응이 필요할 수 있다. 선택적 동결 해제(Selective Unfreezing)를 통해 지각 모델(Perception Model)이 실제 운영 환경의 시각적 특성에 더욱 민감하게 반응하도록 할 수 있다.

실용적인 동결 전략(Practical Freezing Strategy)은 통제된 실험(Controlled Experiment)을 통해 평가해야 한다. 엔지니어는 일관된 데이터 분할(Data Partition)과 평가 지표(Evaluation Metric)를 사용하여 백본 전체 동결, 부분 동결 해제, 점진적 동결 해제, 전체 미세 조정(Full Fine-Tuning)을 비교할 수 있다. 이러한 비교는 추가적인 학습 가능 계층이 의미 있는 성능 개선을 제공하는지, 아니면 단순히 모델 복잡도(Model Complexity)와 학습 비용(Training Cost)만 증가시키는지 판단하는 데 도움을 준다.

검증 성능(Validation Performance)은 추가적인 계층의 동결을 언제 해제할지 결정하는 기준이 되어야 한다. 동결된 백본이 지속적으로 높은 검증 손실(Validation Loss)을 나타내거나 중요한 대상 범주(Target Category)를 구분하지 못한다면 기존 표현이 충분하지 않을 수 있다. 반대로 계층의 동결을 해제한 후 학습 성능(Training Performance)은 향상되지만 검증 성능이 저하된다면 신경망이 과적합되고 있거나 과도하게 적응하고 있을 가능성이 있다.

체크포인트 관리(Checkpoint Management)는 서로 다른 동결 구성(Freezing Configuration)을 실험할 때 중요하다. 기존 사전 학습 가중치(Original Pretrained Weight)를 보존하면 적응 실험이 실패하더라도 초기 상태에서 다시 시작할 수 있다. 중간 체크포인트(Intermediate Checkpoint)에는 어떤 계층이 학습 가능한 상태였는지, 서로 다른 매개변수 그룹에 어떤 학습률이 할당되었는지, 학습 과정에서 어떤 정규화 설정(Normalization Setting)을 사용했는지도 기록해야 한다.

이전에 동결되었던 매개변수가 학습 가능한 상태로 전환될 때는 최적화 알고리즘 구성(Optimizer Configuration)을 검토해야 한다. 새롭게 동결 해제된 매개변수(Newly Unfrozen Parameter)는 기존 최적화 알고리즘 상태(Optimizer State)를 갖고 있지 않을 수 있으므로 최적화 알고리즘에 올바르게 포함되도록 구성해야 한다. 프레임워크와 학습 절차에 따라 최적화 알고리즘 매개변수 그룹을 갱신하거나 의도된 학습률 스케줄(Learning Rate Schedule)을 보존하면서 최적화 알고리즘을 다시 구성해야 할 수도 있다.

계층 동결 및 동결 해제는 궁극적으로 지식 보존(Knowledge Preservation)과 대상 도메인 적응(Target-Domain Adaptation) 사이의 균형을 제어하는 메커니즘을 제공한다. 동결은 유용한 사전 학습 표현을 보호하고 최적화 복잡도(Optimization Complexity)를 감소시키며, 동결 해제는 신경망이 더욱 특화된 시각적 지식을 획득하도록 한다. 적절한 계층, 학습률, 정규화 동작(Normalization Behavior), 적응 일정(Adaptation Schedule)을 선택함으로써 엔지니어는 다양한 컴퓨터 비전 응용 분야(Computer Vision Application)를 위한 효율적이고 신뢰성 있는 전이 학습 작업 흐름(Transfer Learning Workflow)을 구축할 수 있다.

## 08.05 Classifier Head Replacement [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Classifier head replacement is a fundamental operation in transfer learning that adapts a pretrained convolutional neural network (CNN) to a new image classification task. A pretrained network typically contains a classification head designed for the categories of its original training dataset. When the network is transferred to a different application, this original prediction component may no longer match the target task. Replacing it allows the pretrained backbone to retain its learned visual representations while introducing a prediction mechanism suited to the new classification requirements.

The classification head is the final component of a CNN responsible for converting extracted visual features into category predictions. While the backbone identifies useful patterns and generates feature representations, the classifier head maps these representations to output scores associated with specific classes. Its structure may include fully connected layers, activation functions, normalization operations, dropout, and an output layer. The complexity of the head depends on the task, the dimensionality of the extracted features, and the expected relationships between target categories.

In a conventional pretrained image classification network, the original classifier is optimized for a predefined number of categories. For example, an ImageNet-pretrained model may contain an output layer with one thousand units corresponding to the ImageNet classification categories. If the target application involves ten manufacturing defect categories or five product types, the original output dimension is incompatible with the new task. The classifier head must therefore be replaced with a structure whose output dimensions correspond to the target categories.

The fundamental principle of classifier replacement is to preserve the pretrained feature extraction mechanism while modifying the final prediction mapping. The convolutional backbone contains visual knowledge acquired from the source dataset, including edges, textures, shapes, object components, and semantic representations. These features may remain useful even when the original classification categories are completely different from those of the target application. Replacing the classifier allows this existing knowledge to be reused without retaining an irrelevant output structure.

The first step in classifier head replacement is identifying the feature representation produced by the pretrained backbone. Different architectures expose their final features through different internal modules. Some networks use a global average pooling layer followed by a fully connected classifier, while others include additional normalization or projection layers. Understanding the architecture is essential because the replacement head must receive a tensor with the correct dimensionality and structure.

The dimensionality of the backbone output determines the input dimension of the new classifier. For example, if a pretrained backbone produces a feature vector containing 2,048 values, the first fully connected layer of the replacement head must accept 2,048 input features. Incorrect dimensional configuration can cause matrix multiplication errors during forward propagation. Consequently, inspecting the output shape of the backbone before constructing the new classifier is an important implementation practice.

The output dimension of the replacement classifier must correspond to the number of target classes in a conventional single-label classification task. If the target dataset contains eight mutually exclusive categories, the final linear layer generally produces eight output logits. These logits represent unnormalized class scores and are subsequently converted into probabilities using an appropriate activation function or loss formulation. The class-to-index mapping must remain consistent throughout training, validation, and deployment.

A simple classifier head may consist of a single fully connected layer that maps the backbone feature vector directly to the target output categories. This configuration is computationally efficient and often provides a useful baseline for transfer learning. When pretrained features already separate the target categories effectively, a simple linear classifier may achieve satisfactory performance without requiring additional hidden layers or complex transformations.

More complex classifier heads can introduce additional fully connected layers, nonlinear activation functions, and regularization components. A multilayer perceptron can learn nonlinear relationships between extracted visual features and target categories. This may improve performance when the target classification problem contains complex decision boundaries that cannot be adequately represented by a single linear transformation. However, increasing head complexity also introduces additional trainable parameters and potential overfitting.

Dropout is commonly incorporated into classifier heads to reduce overfitting during training. By randomly disabling selected activations, dropout discourages excessive dependence on individual feature dimensions and encourages more robust combinations of visual representations. Its probability should be selected according to dataset size, head complexity, and observed validation behavior. Excessive dropout can weaken learning, particularly when the target dataset contains very limited information.

Batch normalization or layer normalization may also be included in a replacement classifier head when appropriate. These operations help control activation distributions and can improve optimization stability in deeper prediction heads. However, normalization is not always necessary for a simple linear classifier. Its use should be determined by the architecture, batch size, feature distribution, and empirical performance rather than added automatically.

The replacement head is generally initialized with newly generated parameters because the original classifier weights are associated with the source categories. Random initialization methods such as Kaiming initialization or Xavier initialization can provide suitable starting values depending on the activation functions and layer structure. Bias parameters are commonly initialized to zero unless a task-specific initialization strategy is required. Appropriate initialization helps the new classifier begin optimization without unnecessarily disturbing the pretrained backbone.

Classifier replacement can be implemented using different strategies depending on the selected deep learning framework. In PyTorch, the final classification module can be replaced by assigning a new linear or sequential module to the corresponding architecture attribute. In TensorFlow and Keras, a pretrained backbone can be connected to newly constructed dense layers through a functional model or a modified sequential architecture. The exact implementation depends on the original model definition and the location of its classification component.

When replacing the classifier head, engineers must verify that the backbone and new head are connected correctly. The output tensor from the backbone must match the expected input tensor of the new prediction component. Unnecessary flattening, incorrect pooling, or mismatched tensor dimensions can introduce implementation errors. A forward propagation test using a representative input batch is an effective way to confirm that the modified architecture produces outputs with the expected shape.

The choice between freezing the backbone and fine-tuning it should be considered separately from classifier replacement. Replacing the original head does not automatically require modifying the convolutional layers. In feature extractor mode, the backbone remains frozen while the new classifier is trained. In fine-tuning mode, selected backbone layers or the entire network may also become trainable after the replacement head has been introduced.

A common training strategy initially freezes the pretrained backbone and trains only the newly initialized classifier head. This allows the replacement component to learn a meaningful mapping from existing feature representations to the target categories. After the classifier becomes reasonably stable, deeper backbone layers may be unfrozen to improve the alignment between the extracted features and the target classification problem.

Learning rates should reflect the different initialization conditions of the backbone and replacement head. The newly initialized classifier generally requires a larger learning rate because its parameters have not been optimized for the target task. Pretrained backbone parameters, when unfrozen, usually require smaller learning rates to preserve useful visual representations. Separate optimizer parameter groups provide a convenient mechanism for assigning different learning rates to these components.

The loss function must also match the structure of the replacement classifier and the target labeling scheme. For mutually exclusive single-label classification, cross-entropy loss is commonly used with a final layer that produces one logit per category. For multi-label classification, where multiple categories may be simultaneously present, independent sigmoid outputs and a binary cross-entropy objective are generally more appropriate. Selecting an incompatible loss formulation can lead to incorrect probability interpretation and poor optimization behavior.

Class imbalance must be considered when designing and training the replacement head. If certain target categories contain substantially fewer examples than others, the classifier may become biased toward frequently occurring classes. Class-weighted loss functions, balanced sampling, focal loss, or carefully designed data augmentation can help address this problem. Evaluation should include per-class precision, recall, and F1-score rather than relying exclusively on overall accuracy.

The number of target categories is not the only factor influencing classifier design. Some applications involve hierarchical categories, visually similar classes, or outputs with different levels of granularity. A classifier may need to distinguish between broad product families and more specific product variants. In such cases, the prediction head can be designed to reflect the target label structure, provided that the training data and evaluation protocol support the corresponding predictions.

Classifier head replacement is particularly important in industrial computer vision. A pretrained CNN may originally recognize general objects, but an industrial application may require distinguishing product variants, manufacturing defects, assembly conditions, or surface quality levels. Replacing the classifier head enables the existing backbone to support these specialized categories without rebuilding the entire visual representation network from the beginning.

In robotic perception, classifier replacement can support adaptation to new object inventories, operational environments, and application-specific recognition categories. A pretrained backbone may provide general visual features, while the replacement head learns to distinguish objects relevant to a particular robotic task. This can reduce the amount of training required when expanding an existing perception system to recognize additional objects or categories.

Classifier replacement is also relevant to image classification systems that use feature extractors other than conventional CNNs. Vision transformers and hybrid visual architectures may contain classification tokens, projection layers, or task-specific output modules. Although their internal structures differ, the general principle remains the same: preserve reusable pretrained representations and replace the final prediction component with one compatible with the target task.

The quality of a replacement classifier should be evaluated independently from the apparent performance of the pretrained backbone. A poor classifier configuration may prevent useful backbone features from being translated into accurate predictions. Conversely, a simple classifier may perform effectively when the pretrained representation already separates the target categories. Comparing linear heads, multilayer heads, and different regularization configurations can reveal whether additional prediction capacity is necessary.

Validation procedures are essential for determining whether classifier replacement has been successful. Training loss, validation loss, accuracy, precision, recall, and confusion matrices provide complementary information about prediction behavior. A classifier that achieves high training accuracy but poor validation accuracy may have excessive capacity, insufficient regularization, or an inadequate training dataset. Such results should guide adjustments to the classifier architecture and optimization strategy.

The complete classifier configuration should be documented as part of model reproducibility. Important information includes the original pretrained architecture, checkpoint source, backbone output dimension, replacement head structure, target class mapping, initialization method, loss function, optimizer, and learning rate configuration. These details allow the modified model to be reconstructed and evaluated consistently across development and deployment environments.

Classifier head replacement ultimately provides the connection between general pretrained visual representations and application-specific classification requirements. By preserving the backbone and redesigning the final prediction component, transfer learning enables existing visual knowledge to be reused efficiently. Appropriate choices concerning output dimensions, head complexity, initialization, loss functions, regularization, and backbone training status are essential for building accurate, stable, and maintainable computer vision classification systems.

분류기 헤드 교체(Classifier Head Replacement)는 사전 학습된 합성곱 신경망(Pretrained Convolutional Neural Network, CNN)을 새로운 이미지 분류 작업(Image Classification Task)에 적응시키는 전이 학습(Transfer Learning)의 핵심 작업이다. 사전 학습된 신경망은 일반적으로 기존 학습 데이터셋에서 정의된 범주(Category)를 분류하도록 설계된 분류 헤드(Classification Head)를 포함한다. 신경망을 다른 응용 분야로 전이할 때 기존 예측 구성 요소(Prediction Component)는 새로운 대상 작업(Target Task)에 적합하지 않을 수 있다. 따라서 분류기 헤드를 교체하면 사전 학습된 백본(Pretrained Backbone)의 시각적 표현(Visual Representation)을 보존하면서 새로운 분류 요구사항에 적합한 예측 메커니즘(Prediction Mechanism)을 도입할 수 있다.

분류 헤드(Classification Head)는 추출된 시각적 특징(Visual Feature)을 범주 예측(Category Prediction)으로 변환하는 CNN의 최종 구성 요소이다. 백본(Backbone)이 유용한 패턴을 식별하고 특징 표현(Feature Representation)을 생성하는 동안, 분류기 헤드는 이러한 표현을 특정 클래스(Class)에 대응하는 출력 점수(Output Score)로 매핑한다. 분류기 헤드는 완전 연결 계층(Fully Connected Layer), 활성화 함수(Activation Function), 정규화 연산(Normalization Operation), 드롭아웃(Dropout), 출력 계층(Output Layer) 등을 포함할 수 있다. 헤드의 복잡도는 작업의 특성, 추출된 특징의 차원, 대상 범주 사이의 예상 관계에 따라 달라진다.

일반적인 사전 학습 이미지 분류 신경망(Pretrained Image Classification Network)에서 기존 분류기는 사전에 정의된 범주의 수에 맞게 최적화된다. 예를 들어, 이미지넷(ImageNet)에서 사전 학습된 모델은 이미지넷 분류 범주에 대응하는 1,000개의 유닛(Unit)을 가진 출력 계층을 포함할 수 있다. 대상 응용 분야가 10개의 제조 결함 범주(Manufacturing Defect Category) 또는 5개의 제품 유형(Product Type)을 구분해야 한다면 기존 출력 차원(Output Dimension)은 새로운 작업과 호환되지 않는다. 따라서 대상 범주의 수에 맞는 출력 차원을 갖도록 분류기 헤드를 교체해야 한다.

분류기 교체의 기본 원리는 사전 학습된 특징 추출 메커니즘(Feature Extraction Mechanism)을 보존하면서 최종 예측 매핑(Final Prediction Mapping)을 수정하는 것이다. 합성곱 백본(Convolutional Backbone)은 원천 데이터셋(Source Dataset)에서 획득한 에지(Edge), 질감(Texture), 형상(Shape), 객체 구성 요소(Object Component), 의미론적 표현(Semantic Representation) 등의 시각적 지식을 포함한다. 기존 분류 범주가 대상 응용 분야의 범주와 완전히 다르더라도 이러한 특징은 여전히 유용할 수 있다. 분류기 헤드를 교체하면 기존 지식을 재사용하면서 더 이상 필요하지 않은 출력 구조를 유지하지 않아도 된다.

분류기 헤드 교체의 첫 번째 단계는 사전 학습된 백본이 생성하는 특징 표현(Feature Representation)을 식별하는 것이다. 서로 다른 아키텍처(Architecture)는 최종 특징을 각기 다른 내부 모듈을 통해 제공한다. 일부 신경망은 전역 평균 풀링(Global Average Pooling) 계층 다음에 완전 연결 분류기를 배치하지만, 다른 신경망은 추가적인 정규화 계층(Normalization Layer)이나 투영 계층(Projection Layer)을 포함한다. 새로운 분류기 헤드는 올바른 차원과 구조를 가진 텐서(Tensor)를 입력받아야 하므로 기존 아키텍처를 이해하는 것이 중요하다.

백본 출력의 차원(Dimensionality)은 새로운 분류기의 입력 차원(Input Dimension)을 결정한다. 예를 들어, 사전 학습된 백본이 2,048개의 값을 포함하는 특징 벡터(Feature Vector)를 생성한다면 교체할 분류기 헤드의 첫 번째 완전 연결 계층은 2,048개의 입력 특징을 수용해야 한다. 차원 구성이 올바르지 않으면 순전파(Forward Propagation) 과정에서 행렬 곱셈 오류(Matrix Multiplication Error)가 발생할 수 있다. 따라서 새로운 분류기를 구성하기 전에 백본의 출력 형태(Output Shape)를 확인하는 것이 중요한 구현 실무이다.

교체된 분류기의 출력 차원(Output Dimension)은 일반적인 단일 레이블 분류(Single-Label Classification) 작업에서 대상 클래스의 수와 일치해야 한다. 대상 데이터셋에 서로 배타적인 8개의 범주가 있다면 최종 선형 계층(Final Linear Layer)은 일반적으로 8개의 출력 로짓(Output Logit)을 생성한다. 이러한 로짓은 정규화되지 않은 클래스 점수(Unnormalized Class Score)를 나타내며, 이후 적절한 활성화 함수(Activation Function) 또는 손실 함수(Loss Function)를 통해 확률(Probability)로 변환된다. 클래스와 인덱스 사이의 매핑(Class-to-Index Mapping)은 학습, 검증, 배포 과정 전체에서 일관되게 유지해야 한다.

간단한 분류기 헤드(Simple Classifier Head)는 백본 특징 벡터를 대상 출력 범주로 직접 매핑하는 단일 완전 연결 계층으로 구성할 수 있다. 이러한 구성은 계산 효율성이 높으며 전이 학습을 위한 유용한 기준 모델(Baseline Model)을 제공하는 경우가 많다. 사전 학습된 특징이 이미 대상 범주를 효과적으로 분리한다면 추가적인 은닉 계층(Hidden Layer)이나 복잡한 변환 없이도 단순한 선형 분류기(Linear Classifier)가 만족스러운 성능을 달성할 수 있다.

더 복잡한 분류기 헤드에는 추가적인 완전 연결 계층, 비선형 활성화 함수(Nonlinear Activation Function), 정규화 구성 요소(Regularization Component)를 도입할 수 있다. 다층 퍼셉트론(Multilayer Perceptron, MLP)은 추출된 시각 특징과 대상 범주 사이의 비선형 관계(Nonlinear Relationship)를 학습할 수 있다. 이는 단일 선형 변환(Single Linear Transformation)으로 충분히 표현하기 어려운 복잡한 결정 경계(Decision Boundary)가 존재하는 분류 작업에서 성능을 향상시킬 수 있다. 그러나 분류기 헤드의 복잡도가 증가하면 학습 가능한 매개변수(Trainable Parameter)와 과적합(Overfitting) 가능성도 함께 증가한다.

드롭아웃(Dropout)은 학습 과정에서 과적합을 줄이기 위해 분류기 헤드에 일반적으로 포함된다. 선택된 활성화 값(Activation)을 무작위로 비활성화함으로써 드롭아웃은 개별 특징 차원(Feature Dimension)에 대한 과도한 의존을 억제하고 더욱 강건한 시각 표현 조합(Robust Visual Representation Combination)을 학습하도록 유도한다. 드롭아웃 확률(Dropout Probability)은 데이터셋 규모, 분류기 복잡도, 관측된 검증 결과(Validation Behavior)를 고려하여 선택해야 한다. 지나치게 높은 드롭아웃은 대상 데이터셋의 정보가 매우 제한적인 경우 학습 능력을 약화시킬 수 있다.

필요에 따라 배치 정규화(Batch Normalization) 또는 계층 정규화(Layer Normalization)를 교체된 분류기 헤드에 포함할 수도 있다. 이러한 연산은 활성화 분포(Activation Distribution)를 제어하고 더 깊은 예측 헤드(Deeper Prediction Head)에서 최적화 안정성(Optimization Stability)을 향상시키는 데 도움을 준다. 그러나 단순한 선형 분류기에는 정규화가 항상 필요한 것은 아니다. 정규화의 사용 여부는 무조건 추가하기보다 아키텍처, 배치 크기(Batch Size), 특징 분포(Feature Distribution), 실험적 성능(Empirical Performance)을 고려하여 결정해야 한다.

교체된 분류기 헤드는 일반적으로 새로운 매개변수로 초기화한다. 기존 분류기의 가중치(Weight)는 원천 범주(Source Category)에 대응하기 때문이다. 카이밍 초기화(Kaiming Initialization) 또는 자비에 초기화(Xavier Initialization)와 같은 무작위 초기화 방법(Random Initialization Method)은 활성화 함수와 계층 구조에 따라 적절한 시작값을 제공할 수 있다. 특별한 작업별 초기화 전략(Task-Specific Initialization Strategy)이 필요하지 않다면 편향 매개변수(Bias Parameter)는 일반적으로 0으로 초기화한다. 적절한 초기화는 사전 학습된 백본을 불필요하게 변경하지 않으면서 새로운 분류기가 최적화를 시작할 수 있도록 한다.

분류기 교체는 선택한 딥러닝 프레임워크(Deep Learning Framework)에 따라 다양한 방식으로 구현할 수 있다. PyTorch에서는 해당 아키텍처의 속성(Attribute)에 새로운 선형 모듈(Linear Module) 또는 순차 모듈(Sequential Module)을 할당하여 최종 분류 모듈(Final Classification Module)을 교체할 수 있다. TensorFlow와 Keras에서는 사전 학습된 백본을 새로운 밀집 계층(Dense Layer)에 연결하여 함수형 모델(Functional Model)을 구성하거나 기존 순차 아키텍처(Sequential Architecture)를 수정할 수 있다. 구체적인 구현 방식은 기존 모델의 정의와 분류 구성 요소가 위치한 부분에 따라 달라진다.

분류기 헤드를 교체할 때는 백본과 새로운 헤드가 올바르게 연결되었는지 확인해야 한다. 백본에서 출력되는 텐서(Output Tensor)는 새로운 예측 구성 요소의 예상 입력 텐서(Input Tensor)와 일치해야 한다. 불필요한 평탄화(Flattening), 잘못된 풀링(Pooling), 일치하지 않는 텐서 차원(Tensor Dimension)은 구현 오류를 발생시킬 수 있다. 대표적인 입력 배치(Representative Input Batch)를 사용한 순전파 테스트(Forward Propagation Test)는 수정된 아키텍처가 예상된 형태의 출력을 생성하는지 확인하는 효과적인 방법이다.

백본 동결(Backbone Freezing)과 미세 조정(Fine-Tuning) 중 어떤 방식을 선택할지는 분류기 교체와 별도로 고려해야 한다. 기존 분류기 헤드를 교체한다고 해서 합성곱 계층까지 자동으로 수정해야 하는 것은 아니다. 특징 추출기 모드(Feature Extractor Mode)에서는 백본을 동결한 상태로 유지하면서 새로운 분류기를 학습한다. 미세 조정 모드(Fine-Tuning Mode)에서는 새로운 분류기 헤드를 도입한 후 선택된 백본 계층 또는 신경망 전체를 학습 가능한 상태로 전환할 수 있다.

일반적인 학습 전략(Training Strategy)은 사전 학습된 백본을 먼저 동결하고 새롭게 초기화된 분류기 헤드만 학습하는 것이다. 이를 통해 교체된 구성 요소가 기존 특징 표현과 대상 범주 사이의 의미 있는 매핑을 학습할 수 있다. 분류기가 어느 정도 안정화된 후에는 심층 백본 계층(Deep Backbone Layer)의 동결을 해제하여 추출된 특징과 대상 분류 문제(Target Classification Problem) 사이의 정렬(Alignment)을 더욱 향상시킬 수 있다.

학습률(Learning Rate)은 백본과 교체된 분류기 헤드의 서로 다른 초기화 조건을 반영해야 한다. 새롭게 초기화된 분류기는 대상 작업에 맞게 최적화되지 않은 매개변수를 포함하므로 일반적으로 더 높은 학습률이 필요하다. 동결이 해제된 사전 학습 백본 매개변수에는 유용한 시각 표현을 보존하기 위해 일반적으로 더 낮은 학습률을 적용한다. 별도의 최적화 알고리즘 매개변수 그룹(Optimizer Parameter Group)을 사용하면 이러한 구성 요소에 서로 다른 학습률을 편리하게 할당할 수 있다.

손실 함수(Loss Function)도 교체된 분류기의 구조와 대상 레이블링 방식(Target Labeling Scheme)에 부합해야 한다. 서로 배타적인 단일 레이블 분류에서는 일반적으로 범주별 로짓을 하나씩 출력하는 최종 계층과 함께 교차 엔트로피 손실(Cross-Entropy Loss)을 사용한다. 여러 범주가 동시에 존재할 수 있는 다중 레이블 분류(Multi-Label Classification)에서는 독립적인 시그모이드 출력(Independent Sigmoid Output)과 이진 교차 엔트로피(Binary Cross-Entropy) 목적 함수가 일반적으로 더 적합하다. 호환되지 않는 손실 함수를 선택하면 확률 해석(Probability Interpretation)이 잘못되고 최적화 성능이 저하될 수 있다.

분류기 헤드를 설계하고 학습할 때는 클래스 불균형(Class Imbalance)을 고려해야 한다. 특정 대상 범주의 표본 수가 다른 범주보다 현저히 적다면 분류기는 빈번하게 나타나는 클래스에 편향될 수 있다. 클래스 가중 손실 함수(Class-Weighted Loss Function), 균형 샘플링(Balanced Sampling), 포컬 손실(Focal Loss), 신중하게 설계된 데이터 증강(Data Augmentation)은 이러한 문제를 해결하는 데 도움을 줄 수 있다. 평가는 전체 정확도(Overall Accuracy)에만 의존하지 말고 클래스별 정밀도(Per-Class Precision), 재현율(Recall), F1 점수(F1-Score)를 포함해야 한다.

대상 범주의 수만이 분류기 설계에 영향을 미치는 요소는 아니다. 일부 응용 분야에는 계층적 범주(Hierarchical Category), 시각적으로 유사한 클래스(Visually Similar Class), 서로 다른 세분화 수준(Granularity Level)을 가진 출력이 존재한다. 분류기는 광범위한 제품 계열(Product Family)과 더욱 구체적인 제품 변형(Product Variant)을 구분해야 할 수 있다. 이러한 경우 학습 데이터와 평가 프로토콜(Evaluation Protocol)이 해당 예측을 지원한다면 대상 레이블 구조(Target Label Structure)를 반영하도록 예측 헤드를 설계할 수 있다.

분류기 헤드 교체는 산업용 컴퓨터 비전(Industrial Computer Vision)에서 특히 중요하다. 사전 학습된 CNN은 원래 일반적인 객체를 인식하도록 학습되었더라도 산업용 응용 분야에서는 제품 변형(Product Variant), 제조 결함(Manufacturing Defect), 조립 상태(Assembly Condition), 표면 품질(Surface Quality)을 구분해야 할 수 있다. 분류기 헤드를 교체하면 전체 시각 표현 네트워크(Visual Representation Network)를 처음부터 다시 구축하지 않고도 기존 백본이 이러한 특수 목적 범주(Specialized Category)를 지원할 수 있다.

로봇 지각(Robotic Perception)에서도 분류기 교체는 새로운 객체 목록(Object Inventory), 운영 환경(Operational Environment), 응용 분야 특화 인식 범주(Application-Specific Recognition Category)에 대한 적응을 지원할 수 있다. 사전 학습된 백본은 일반적인 시각 특징을 제공하고, 교체된 분류기 헤드는 특정 로봇 작업(Robotic Task)에 필요한 객체를 구분하도록 학습할 수 있다. 이를 통해 기존 지각 시스템(Perception System)이 추가적인 객체나 범주를 인식하도록 확장할 때 필요한 학습량을 줄일 수 있다.

분류기 헤드 교체는 기존 CNN 이외의 특징 추출기를 사용하는 이미지 분류 시스템(Image Classification System)에도 적용할 수 있다. 비전 트랜스포머(Vision Transformer)와 하이브리드 시각 아키텍처(Hybrid Visual Architecture)는 분류 토큰(Classification Token), 투영 계층(Projection Layer), 작업 특화 출력 모듈(Task-Specific Output Module)을 포함할 수 있다. 내부 구조는 서로 다르지만 기본 원리는 동일하다. 재사용 가능한 사전 학습 표현(Reusable Pretrained Representation)을 보존하고 최종 예측 구성 요소(Final Prediction Component)를 대상 작업에 적합하도록 교체하는 것이다.

교체된 분류기의 품질은 사전 학습된 백본의 외형적인 성능과 별도로 평가해야 한다. 잘못된 분류기 구성(Classifier Configuration)은 유용한 백본 특징이 정확한 예측으로 변환되는 것을 방해할 수 있다. 반대로 사전 학습된 표현이 이미 대상 범주를 분리하고 있다면 단순한 분류기만으로도 효과적인 성능을 발휘할 수 있다. 선형 분류기 헤드(Linear Classifier Head), 다층 분류기 헤드(Multilayer Classifier Head), 다양한 정규화 구성을 비교하면 추가적인 예측 용량(Prediction Capacity)이 필요한지 판단할 수 있다.

분류기 교체가 성공적으로 수행되었는지 판단하려면 검증 절차(Validation Procedure)가 필수적이다. 학습 손실(Training Loss), 검증 손실(Validation Loss), 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 혼동 행렬(Confusion Matrix)은 예측 동작(Prediction Behavior)에 대한 상호 보완적인 정보를 제공한다. 학습 정확도는 높지만 검증 정확도가 낮은 분류기는 과도한 모델 용량(Excessive Model Capacity), 불충분한 정규화(Insufficient Regularization), 부적절한 학습 데이터셋(Inadequate Training Dataset)을 가지고 있을 수 있다. 이러한 결과를 바탕으로 분류기 아키텍처와 최적화 전략을 조정해야 한다.

모델 재현성(Model Reproducibility)을 확보하기 위해 전체 분류기 구성(Classifier Configuration)을 문서화해야 한다. 중요한 정보에는 기존 사전 학습 아키텍처(Original Pretrained Architecture), 체크포인트 출처(Checkpoint Source), 백본 출력 차원(Backbone Output Dimension), 교체된 헤드 구조(Replacement Head Structure), 대상 클래스 매핑(Target Class Mapping), 초기화 방법(Initialization Method), 손실 함수, 최적화 알고리즘(Optimizer), 학습률 구성이 포함된다. 이러한 세부 정보는 수정된 모델을 재구성하고 개발 환경과 배포 환경에서 일관되게 평가할 수 있도록 한다.

분류기 헤드 교체는 궁극적으로 일반적인 사전 학습 시각 표현(General Pretrained Visual Representation)과 응용 분야 특화 분류 요구사항(Application-Specific Classification Requirement)을 연결하는 역할을 한다. 백본을 보존하고 최종 예측 구성 요소를 재설계함으로써 전이 학습은 기존의 시각적 지식을 효율적으로 재사용할 수 있도록 한다. 출력 차원, 분류기 복잡도, 초기화, 손실 함수, 정규화, 백본 학습 상태를 적절하게 선택하는 것은 정확하고 안정적이며 유지 관리가 가능한 컴퓨터 비전 분류 시스템(Computer Vision Classification System)을 구축하는 데 필수적이다.

## 08.06 Domain Adaptation for CV

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Domain adaptation is an important research and engineering area in computer vision that focuses on transferring visual knowledge from a source domain to a target domain when their data distributions differ. A model trained on one dataset may achieve strong performance under its original training conditions but perform poorly when deployed in a different environment. Domain adaptation addresses this problem by modifying learned representations, training procedures, or data distributions so that the model can operate reliably under new visual conditions.

The fundamental challenge arises because computer vision models learn statistical relationships from their training data rather than acquiring universally valid representations. Differences in cameras, illumination, image resolution, backgrounds, object appearance, weather, and sensor characteristics can change the distribution of visual inputs. Even when the semantic categories remain identical, these variations may cause a model to produce inaccurate predictions because its learned features are strongly associated with the source environment.

Domain adaptation is closely related to transfer learning, but the two concepts emphasize different aspects of knowledge reuse. Transfer learning broadly concerns reusing previously acquired knowledge for a new task or dataset. Domain adaptation specifically addresses differences between the source and target data distributions, often while maintaining the same or closely related prediction objective. Its primary goal is to reduce the performance degradation caused by domain shift.

The source domain represents the original data environment used to train a model, while the target domain represents the environment in which the model must operate. Each domain can be described through its input distribution, label distribution, and relationship between inputs and labels. Domain adaptation becomes necessary when one or more of these statistical characteristics differ significantly between the two environments.

A common form of domain shift occurs when the input distributions differ while the underlying classification objective remains unchanged. For example, a model trained using images captured under controlled indoor lighting may need to recognize the same objects in outdoor environments. The object categories remain consistent, but changes in illumination, shadows, reflections, and background structures alter the visual characteristics presented to the network.

Covariate shift describes a situation in which the input distribution changes while the relationship between input features and target labels remains relatively stable. In computer vision, this may occur when the same products are captured using different cameras or under different lighting conditions. A model may encounter unfamiliar pixel distributions even though the visual evidence required to identify each category remains fundamentally similar.

Label shift occurs when the distribution of target categories changes between the source and target domains. For example, a manufacturing inspection system may encounter a higher proportion of defective products after a production process changes. The visual characteristics of individual categories may remain relatively consistent, but the frequency of each category changes. This can affect prediction calibration and decision thresholds.

Concept shift occurs when the relationship between visual inputs and their corresponding labels changes. This situation is more difficult because the original decision rules may no longer be appropriate. For example, a quality inspection system may operate under revised defect definitions, or a classification task may adopt new criteria for distinguishing acceptable and unacceptable products. Such changes may require updated annotations, revised objectives, or additional supervised training.

Domain adaptation strategies depend strongly on the availability of target-domain labels. In supervised domain adaptation, labeled target examples are available and can be used directly to optimize the model. The training process combines previously learned representations with target-specific supervision, allowing the network to adapt its parameters to the new environment.

Semi-supervised domain adaptation uses a limited number of labeled target examples together with a larger collection of unlabeled target images. This approach is particularly useful when manual annotation is expensive but a small representative labeled dataset can be obtained. The labeled examples provide reliable task-specific guidance, while unlabeled data help the model capture broader target-domain visual characteristics.

Unsupervised domain adaptation assumes that target-domain images are available without corresponding labels. The model must therefore learn to reduce the difference between source and target representations without relying on direct target-label supervision. Common approaches include feature distribution alignment, adversarial learning, image translation, and self-training. The effectiveness of these methods depends on the quality of the source labels and the relationship between the two domains.

Domain adaptation can also be performed through pretrained backbone fine-tuning. A pretrained CNN initially provides general visual representations, which are subsequently adapted using target-domain images. Depending on label availability and domain similarity, engineers may freeze early layers, unfreeze deeper layers, or optimize the entire network. This approach provides a practical baseline before more specialized domain adaptation techniques are introduced.

Feature alignment is one of the major principles underlying domain adaptation. The objective is to transform source and target images into feature representations that share sufficiently similar statistical characteristics while preserving the information necessary for the prediction task. If visually equivalent objects generate significantly different feature distributions across domains, a classifier trained on source features may not generalize reliably to target examples.

Distribution alignment can be implemented using statistical distance measures. Maximum Mean Discrepancy (MMD) compares the distributions of source and target feature representations through differences in their mean embeddings in a reproducing kernel Hilbert space. Minimizing this discrepancy encourages the network to produce more similar feature distributions across domains, although excessive alignment can remove useful class-specific information.

Other approaches use covariance-based alignment to compare the statistical structures of feature representations. Deep CORAL, for example, minimizes differences between the covariance matrices of source and target features. This encourages the model to reduce discrepancies in feature correlations without requiring explicit target labels. Such methods can be integrated into training objectives alongside the original classification loss.

Adversarial domain adaptation introduces a domain discriminator that attempts to identify whether a feature representation originates from the source or target domain. The feature extractor is trained to generate representations that make this discrimination difficult while preserving task-relevant information. This adversarial relationship encourages domain-invariant representations that are less sensitive to differences in acquisition environments.

Domain-adversarial neural networks commonly use gradient reversal mechanisms to implement this objective. During forward propagation, the domain classifier attempts to predict the domain identity of each feature representation. During backward propagation, the gradient reversal layer changes the direction of the gradient passed to the feature extractor. As a result, the feature extractor learns representations that reduce domain discrimination while maintaining classification capability.

Image-level adaptation focuses on reducing visual differences before or during feature extraction. Image translation methods can transform source-domain images into an appearance more similar to the target domain while preserving relevant semantic structures. Generative adversarial networks and image-to-image translation models can be used to modify illumination, texture, color distribution, or environmental appearance.

CycleGAN is a representative image translation architecture that learns mappings between two visual domains without requiring paired training images. It can transform images from one domain into another while attempting to preserve important structural characteristics. In computer vision applications, this approach may help bridge differences between synthetic and real images, daytime and nighttime scenes, or different visual acquisition environments.

However, image translation introduces additional risks. A generated image may contain altered textures, missing details, or artificial structures that were not present in the original input. If these changes affect task-relevant characteristics, the adapted model may learn misleading relationships. Consequently, image translation quality should be evaluated not only through visual similarity but also through preservation of the semantic information required by the target task.

Self-training is another important approach to unsupervised domain adaptation. The model first predicts labels for unlabeled target images and selects sufficiently confident predictions as pseudo-labels. These pseudo-labeled examples are then incorporated into subsequent training iterations. Through repeated prediction and retraining, the model gradually adapts its representations to target-domain data without requiring manual labels for every image.

Pseudo-labeling must be applied carefully because incorrect predictions can reinforce existing model errors. Confidence thresholds, class-balanced sampling, teacher-student architectures, and consistency regularization can improve the reliability of pseudo-label selection. Engineers should also monitor the distribution of pseudo-labels to detect situations in which the model assigns excessive predictions to a small number of categories.

Consistency regularization encourages a model to produce similar predictions when the same image is presented under different transformations. In domain adaptation, this principle can help stabilize predictions for unlabeled target images. Weak and strong augmentation strategies may be combined so that predictions generated from a relatively unchanged image provide supervisory signals for more heavily transformed versions.

Domain adaptation is especially important in synthetic-to-real transfer. Synthetic datasets can provide large quantities of accurately labeled images generated through simulation or rendering. However, simulated images may differ from real camera observations in lighting, material properties, reflections, texture complexity, and sensor noise. Adapting models trained on synthetic data to real environments is therefore a major challenge in robotics, autonomous systems, and industrial computer vision.

In autonomous driving, models may need to operate across different cities, countries, weather conditions, road surfaces, and camera systems. A network trained using one geographic environment may encounter different traffic patterns, road markings, vehicle appearances, and illumination conditions elsewhere. Domain adaptation can improve robustness by reducing dependence on the visual characteristics of the original training environment.

Industrial computer vision presents another important application. A defect detection model developed for one manufacturing facility may need to operate at another facility using different cameras, production lines, materials, and illumination configurations. Even when the product categories remain identical, these changes can produce substantial domain shift. Target-domain adaptation can reduce the need to collect and annotate a completely new dataset.

Medical imaging also involves significant domain differences across hospitals, scanners, acquisition protocols, and patient populations. A model trained on images from one institution may not generalize reliably to another because image contrast, resolution, equipment characteristics, and population distributions differ. Domain adaptation can improve cross-institutional performance, although clinical validation and careful management of label quality remain essential.

Domain adaptation must be evaluated using representative target-domain validation data whenever possible. Source-domain accuracy alone cannot demonstrate successful adaptation because the objective is to improve performance under changed conditions. Evaluation should consider target-domain accuracy, precision, recall, F1-score, calibration, and robustness across relevant subgroups or environmental conditions.

A critical challenge is that feature alignment does not automatically guarantee semantic alignment. Two domains may contain visually similar features associated with different classes, or visually different features associated with the same class. Excessive domain invariance can therefore cause negative transfer by removing information necessary for distinguishing target categories. Adaptation objectives must preserve both domain robustness and class discrimination.

The reliability of domain adaptation also depends on detecting target samples that fall outside the source model\'s learned representation space. Such samples may represent previously unseen objects, unknown defect types, or substantially different operating conditions. Out-of-distribution detection and uncertainty estimation can help identify these cases and prevent the system from treating unfamiliar inputs as confidently recognized categories.

In practical systems, domain adaptation should be treated as an ongoing model maintenance process rather than a one-time training operation. Changes in cameras, production equipment, environmental conditions, or operating procedures can introduce new forms of domain shift after deployment. Monitoring input distributions, prediction confidence, error patterns, and model performance can provide early indications that additional adaptation is required.

Domain adaptation ultimately enables computer vision systems to maintain reliable performance when visual data distributions change between development and deployment. By combining feature alignment, adversarial learning, image translation, pseudo-labeling, and target-domain fine-tuning, engineers can reduce dependence on a single training environment. The central challenge is to adapt representations to new visual conditions while preserving the semantic information and decision boundaries required for accurate and robust perception.

도메인 적응(Domain Adaptation)은 데이터 분포(Data Distribution)가 서로 다른 원천 도메인(Source Domain)에서 대상 도메인(Target Domain)으로 시각적 지식(Visual Knowledge)을 전이하는 데 초점을 맞추는 컴퓨터 비전(Computer Vision)의 중요한 연구 및 엔지니어링 분야이다. 한 데이터셋에서 학습된 모델은 기존 학습 조건에서는 우수한 성능을 달성할 수 있지만, 다른 환경에 배포되면 성능이 저하될 수 있다. 도메인 적응은 학습된 표현(Learned Representation), 학습 절차(Training Procedure), 데이터 분포를 수정하여 새로운 시각적 조건에서도 모델이 신뢰성 있게 동작하도록 하는 문제를 해결한다.

근본적인 문제는 컴퓨터 비전 모델이 보편적으로 유효한 표현을 획득하는 것이 아니라 학습 데이터에서 통계적 관계(Statistical Relationship)를 학습한다는 점에서 발생한다. 카메라, 조명, 이미지 해상도(Image Resolution), 배경(Background), 객체 외형(Object Appearance), 날씨(Weather), 센서 특성(Sensor Characteristic)의 차이는 시각적 입력의 분포를 변화시킬 수 있다. 의미론적 범주(Semantic Category)가 동일하더라도 이러한 변화는 모델이 원천 환경과 강하게 연관된 특징을 학습했기 때문에 부정확한 예측을 생성하도록 만들 수 있다.

도메인 적응은 전이 학습(Transfer Learning)과 밀접하게 관련되어 있지만, 두 개념은 지식 재사용(Knowledge Reuse)의 서로 다른 측면을 강조한다. 전이 학습은 새로운 작업이나 데이터셋을 위해 이전에 획득한 지식을 재사용하는 광범위한 개념이다. 반면 도메인 적응은 일반적으로 동일하거나 밀접하게 관련된 예측 목표(Prediction Objective)를 유지하면서 원천 데이터 분포와 대상 데이터 분포 사이의 차이를 해결하는 데 초점을 맞춘다. 주요 목표는 도메인 이동(Domain Shift)으로 인해 발생하는 성능 저하를 감소시키는 것이다.

원천 도메인은 모델을 학습하는 데 사용된 기존 데이터 환경을 나타내며, 대상 도메인은 모델이 실제로 동작해야 하는 환경을 나타낸다. 각 도메인은 입력 분포(Input Distribution), 레이블 분포(Label Distribution), 입력과 레이블 사이의 관계를 통해 설명할 수 있다. 두 환경 사이에서 이러한 통계적 특성 중 하나 이상이 상당히 달라지면 도메인 적응이 필요해진다.

일반적인 도메인 이동 형태 중 하나는 기저 분류 목표(Underlying Classification Objective)는 동일하게 유지되면서 입력 분포가 달라지는 경우이다. 예를 들어, 통제된 실내 조명 조건에서 촬영한 이미지로 학습된 모델이 실외 환경에서도 동일한 객체를 인식해야 할 수 있다. 객체 범주는 동일하지만 조명, 그림자(Shadow), 반사(Reflection), 배경 구조(Background Structure)의 변화로 인해 신경망에 입력되는 시각적 특성이 달라진다.

공변량 이동(Covariate Shift)은 입력 특징(Input Feature)과 대상 레이블(Target Label) 사이의 관계가 상대적으로 안정적으로 유지되는 동안 입력 분포가 변화하는 상황을 의미한다. 컴퓨터 비전에서는 동일한 제품을 서로 다른 카메라나 조명 조건에서 촬영할 때 이러한 현상이 발생할 수 있다. 각 범주를 식별하는 데 필요한 시각적 증거는 본질적으로 유사하더라도 모델은 익숙하지 않은 픽셀 분포(Pixel Distribution)를 접할 수 있다.

레이블 이동(Label Shift)은 원천 도메인과 대상 도메인 사이에서 대상 범주의 분포가 변화하는 경우에 발생한다. 예를 들어, 제조 공정이 변경된 이후 제조 검사 시스템(Manufacturing Inspection System)에서 결함 제품의 비율이 증가할 수 있다. 개별 범주의 시각적 특성은 비교적 일관되게 유지되지만 각 범주의 출현 빈도는 달라진다. 이러한 변화는 예측 보정(Prediction Calibration)과 결정 임계값(Decision Threshold)에 영향을 미칠 수 있다.

개념 이동(Concept Shift)은 시각적 입력과 해당 레이블 사이의 관계가 변화하는 상황을 의미한다. 이러한 상황은 기존의 결정 규칙(Decision Rule)이 더 이상 적절하지 않을 수 있기 때문에 해결하기가 더욱 어렵다. 예를 들어, 품질 검사 시스템에서 결함 정의(Defect Definition)가 개정되거나 분류 작업에서 적합 제품과 부적합 제품을 구분하는 새로운 기준이 도입될 수 있다. 이러한 변화에는 레이블 재정의, 목표 수정 또는 추가적인 지도 학습(Supervised Training)이 필요할 수 있다.

도메인 적응 전략(Domain Adaptation Strategy)은 대상 도메인 레이블의 사용 가능성에 크게 의존한다. 지도 도메인 적응(Supervised Domain Adaptation)에서는 레이블이 지정된 대상 표본(Labeled Target Sample)을 사용할 수 있으며, 이를 모델 최적화에 직접 활용할 수 있다. 학습 과정에서는 기존에 학습된 표현과 대상 특화 지도 정보(Target-Specific Supervision)를 결합하여 신경망의 매개변수가 새로운 환경에 적응하도록 한다.

준지도 도메인 적응(Semi-Supervised Domain Adaptation)은 제한된 수의 레이블이 지정된 대상 표본과 더 많은 수의 레이블이 없는 대상 이미지(Unlabeled Target Image)를 함께 사용한다. 수동 주석 작업의 비용은 높지만 소규모의 대표적인 레이블 데이터셋(Representative Labeled Dataset)을 확보할 수 있는 경우에 특히 유용하다. 레이블이 지정된 표본은 신뢰성 있는 작업 특화 학습 정보(Task-Specific Learning Information)를 제공하고, 레이블이 없는 데이터는 대상 도메인의 더욱 광범위한 시각적 특성을 모델이 포착하도록 돕는다.

비지도 도메인 적응(Unsupervised Domain Adaptation)은 대상 도메인 이미지가 제공되지만 이에 대응하는 레이블은 없는 상황을 가정한다. 따라서 모델은 직접적인 대상 레이블 지도(Target-Label Supervision)에 의존하지 않고 원천 표현과 대상 표현 사이의 차이를 감소시키는 방법을 학습해야 한다. 일반적인 접근 방식에는 특징 분포 정렬(Feature Distribution Alignment), 적대적 학습(Adversarial Learning), 이미지 변환(Image Translation), 자기 학습(Self-Training)이 포함된다. 이러한 방법의 효과는 원천 레이블의 품질과 두 도메인 사이의 관계에 따라 달라진다.

사전 학습된 백본의 미세 조정(Pretrained Backbone Fine-Tuning)을 통해서도 도메인 적응을 수행할 수 있다. 사전 학습된 CNN은 먼저 일반적인 시각 표현을 제공하고, 이후 대상 도메인 이미지를 사용하여 적응된다. 레이블의 사용 가능성과 도메인 유사성에 따라 엔지니어는 초기 계층을 동결하거나 심층 계층의 동결을 해제하거나 신경망 전체를 최적화할 수 있다. 이러한 접근 방식은 더욱 특화된 도메인 적응 기법을 도입하기 전에 실용적인 기준 모델(Baseline Model)을 제공한다.

특징 정렬(Feature Alignment)은 도메인 적응을 구성하는 주요 원리 중 하나이다. 목표는 원천 이미지와 대상 이미지를 예측 작업에 필요한 정보를 보존하면서 충분히 유사한 통계적 특성을 갖는 특징 표현으로 변환하는 것이다. 시각적으로 동일한 객체가 도메인에 따라 상당히 다른 특징 분포를 생성한다면 원천 특징으로 학습된 분류기는 대상 표본에 대해 신뢰성 있게 일반화하지 못할 수 있다.

분포 정렬(Distribution Alignment)은 통계적 거리 측정 방법(Statistical Distance Measure)을 사용하여 구현할 수 있다. 최대 평균 불일치(Maximum Mean Discrepancy, MMD)는 재생 커널 힐베르트 공간(Reproducing Kernel Hilbert Space)에서의 평균 임베딩(Mean Embedding) 차이를 통해 원천 특징 표현과 대상 특징 표현의 분포를 비교한다. 이러한 불일치를 최소화하면 신경망이 도메인 전반에서 더욱 유사한 특징 분포를 생성하도록 유도할 수 있다. 그러나 과도한 정렬은 유용한 클래스별 정보(Class-Specific Information)를 제거할 수 있다.

다른 접근 방식에서는 특징 표현의 통계적 구조를 비교하기 위해 공분산 기반 정렬(Covariance-Based Alignment)을 사용한다. 예를 들어, Deep CORAL은 원천 특징과 대상 특징의 공분산 행렬(Covariance Matrix) 사이의 차이를 최소화한다. 이를 통해 명시적인 대상 레이블 없이도 특징 상관관계(Feature Correlation)의 불일치를 감소시키도록 모델을 유도한다. 이러한 방법은 기존 분류 손실(Classification Loss)과 함께 학습 목적 함수(Training Objective)에 통합할 수 있다.

적대적 도메인 적응(Adversarial Domain Adaptation)은 특징 표현이 원천 도메인에서 생성되었는지 대상 도메인에서 생성되었는지 식별하려는 도메인 판별기(Domain Discriminator)를 도입한다. 특징 추출기(Feature Extractor)는 작업에 필요한 정보를 보존하면서 도메인 판별이 어려운 표현을 생성하도록 학습한다. 이러한 적대적 관계(Adversarial Relationship)는 데이터 획득 환경(Acquisition Environment)의 차이에 덜 민감한 도메인 불변 표현(Domain-Invariant Representation)을 학습하도록 유도한다.

도메인 적대적 신경망(Domain-Adversarial Neural Network)은 일반적으로 기울기 역전 메커니즘(Gradient Reversal Mechanism)을 사용하여 이러한 목표를 구현한다. 순전파(Forward Propagation) 과정에서 도메인 분류기(Domain Classifier)는 각 특징 표현의 도메인 정체성(Domain Identity)을 예측하려고 시도한다. 역전파(Backward Propagation) 과정에서는 기울기 역전 계층(Gradient Reversal Layer)이 특징 추출기로 전달되는 기울기의 방향을 변경한다. 그 결과 특징 추출기는 분류 능력을 유지하면서 도메인 판별 가능성을 감소시키는 표현을 학습한다.

이미지 수준 적응(Image-Level Adaptation)은 특징 추출 이전 또는 추출 과정에서 시각적 차이를 감소시키는 데 초점을 맞춘다. 이미지 변환 방법(Image Translation Method)은 의미론적 구조(Semantic Structure)를 보존하면서 원천 도메인 이미지를 대상 도메인과 더욱 유사한 외형으로 변환할 수 있다. 생성적 적대 신경망(Generative Adversarial Network, GAN)과 이미지 간 변환 모델(Image-to-Image Translation Model)은 조명, 질감, 색상 분포(Color Distribution), 환경적 외형(Environmental Appearance)을 변경하는 데 사용할 수 있다.

CycleGAN은 쌍으로 구성된 학습 이미지(Paired Training Image)를 요구하지 않고 두 시각적 도메인 사이의 매핑(Mapping)을 학습하는 대표적인 이미지 변환 아키텍처이다. 중요한 구조적 특성을 보존하면서 한 도메인의 이미지를 다른 도메인으로 변환할 수 있다. 컴퓨터 비전 응용 분야에서는 합성 이미지와 실제 이미지, 주간 장면과 야간 장면, 서로 다른 시각적 데이터 획득 환경 사이의 차이를 연결하는 데 도움을 줄 수 있다.

그러나 이미지 변환(Image Translation)은 추가적인 위험을 발생시킨다. 생성된 이미지에는 원본에 없던 변경된 질감, 누락된 세부 정보, 인공적인 구조가 포함될 수 있다. 이러한 변경이 작업에 중요한 특성(Task-Relevant Characteristic)에 영향을 미치면 적응된 모델은 잘못된 관계를 학습할 수 있다. 따라서 이미지 변환의 품질은 시각적 유사성뿐만 아니라 대상 작업에 필요한 의미론적 정보의 보존 여부를 기준으로 평가해야 한다.

자기 학습(Self-Training)은 비지도 도메인 적응을 위한 또 다른 중요한 접근 방식이다. 모델은 먼저 레이블이 없는 대상 이미지에 대한 예측을 수행하고, 충분히 높은 신뢰도(Confidence)를 가진 예측을 의사 레이블(Pseudo-Label)로 선택한다. 이후 이러한 의사 레이블이 지정된 표본을 다음 학습 반복 과정에 포함한다. 예측과 재학습을 반복하면서 모델은 모든 이미지에 수동으로 레이블을 지정하지 않고도 점진적으로 대상 도메인 데이터에 적응할 수 있다.

의사 레이블링(Pseudo-Labeling)은 잘못된 예측이 기존 모델의 오류를 강화할 수 있기 때문에 신중하게 적용해야 한다. 신뢰도 임계값(Confidence Threshold), 클래스 균형 샘플링(Class-Balanced Sampling), 교사-학생 아키텍처(Teacher-Student Architecture), 일관성 정규화(Consistency Regularization)는 의사 레이블 선택의 신뢰성을 향상시킬 수 있다. 또한 모델이 소수의 범주에 과도하게 많은 예측을 할당하는 상황을 감지하기 위해 의사 레이블의 분포를 모니터링해야 한다.

일관성 정규화(Consistency Regularization)는 동일한 이미지가 서로 다른 변환을 거쳐 입력되더라도 모델이 유사한 예측을 생성하도록 유도한다. 도메인 적응에서는 이러한 원리를 통해 레이블이 없는 대상 이미지에 대한 예측을 안정화할 수 있다. 약한 증강(Weak Augmentation)과 강한 증강(Strong Augmentation) 전략을 결합하여 상대적으로 변경이 적은 이미지에서 생성된 예측을 더욱 강하게 변환된 이미지의 지도 신호(Supervisory Signal)로 사용할 수 있다.

도메인 적응은 합성 데이터에서 실제 데이터로의 전이(Synthetic-to-Real Transfer)에서 특히 중요하다. 합성 데이터셋(Synthetic Dataset)은 시뮬레이션(Simulation)이나 렌더링(Rendering)을 통해 정확한 레이블이 지정된 대량의 이미지를 제공할 수 있다. 그러나 시뮬레이션 이미지는 조명, 재료 특성(Material Property), 반사, 질감 복잡도(Texture Complexity), 센서 잡음(Sensor Noise) 측면에서 실제 카메라 관측과 차이가 있을 수 있다. 따라서 합성 데이터로 학습된 모델을 실제 환경에 적응시키는 것은 로봇공학(Robotics), 자율 시스템(Autonomous System), 산업용 컴퓨터 비전에서 중요한 과제이다.

자율주행(Autonomous Driving)에서는 서로 다른 도시, 국가, 기상 조건(Weather Condition), 도로 표면(Road Surface), 카메라 시스템에서 모델이 동작해야 할 수 있다. 한 지역의 지리적 환경에서 학습된 신경망은 다른 지역에서 서로 다른 교통 패턴(Traffic Pattern), 도로 표시(Road Marking), 차량 외형(Vehicle Appearance), 조명 조건을 접할 수 있다. 도메인 적응은 기존 학습 환경의 시각적 특성에 대한 의존도를 줄임으로써 강건성(Robustness)을 향상시킬 수 있다.

산업용 컴퓨터 비전(Industrial Computer Vision)도 중요한 응용 분야이다. 한 제조 시설에서 개발된 결함 검출 모델(Defect Detection Model)을 서로 다른 카메라, 생산 라인(Production Line), 재료, 조명 구성을 사용하는 다른 제조 시설에서 운영해야 할 수 있다. 제품 범주는 동일하더라도 이러한 변화는 상당한 도메인 이동을 발생시킬 수 있다. 대상 도메인 적응(Target-Domain Adaptation)은 완전히 새로운 데이터셋을 수집하고 주석을 지정해야 하는 필요성을 줄일 수 있다.

의료 영상(Medical Imaging)에서도 병원, 스캐너(Scanner), 영상 획득 프로토콜(Acquisition Protocol), 환자 집단(Patient Population)에 따라 상당한 도메인 차이가 발생한다. 한 의료 기관의 이미지로 학습된 모델은 이미지 대비(Image Contrast), 해상도, 장비 특성, 환자 집단의 분포가 다르기 때문에 다른 의료 기관에서 신뢰성 있게 일반화하지 못할 수 있다. 도메인 적응은 의료 기관 간 성능(Cross-Institutional Performance)을 향상시킬 수 있지만, 임상적 검증(Clinical Validation)과 레이블 품질(Label Quality)의 신중한 관리는 여전히 필수적이다.

가능한 경우 도메인 적응은 대표성 있는 대상 도메인 검증 데이터(Representative Target-Domain Validation Data)를 사용하여 평가해야 한다. 원천 도메인 정확도(Source-Domain Accuracy)만으로는 성공적인 적응을 입증할 수 없다. 도메인 적응의 목표는 변화된 환경에서 성능을 향상시키는 것이기 때문이다. 평가에는 대상 도메인 정확도(Target-Domain Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 보정 성능(Calibration), 관련 하위 집단 또는 환경 조건에서의 강건성이 포함되어야 한다.

중요한 과제 중 하나는 특징 정렬(Feature Alignment)이 의미론적 정렬(Semantic Alignment)을 자동으로 보장하지 않는다는 점이다. 두 도메인에는 서로 다른 클래스와 연관된 시각적으로 유사한 특징이 존재할 수 있으며, 반대로 동일한 클래스와 연관되어 있지만 시각적으로 다른 특징이 존재할 수도 있다. 따라서 과도한 도메인 불변성(Domain Invariance)은 대상 범주를 구분하는 데 필요한 정보를 제거하여 부정적 전이(Negative Transfer)를 발생시킬 수 있다. 적응 목표(Adaptation Objective)는 도메인 강건성과 클래스 판별력(Class Discrimination)을 모두 보존해야 한다.

도메인 적응의 신뢰성은 원천 모델이 학습한 표현 공간(Representation Space)을 벗어나는 대상 표본을 감지하는 능력에도 의존한다. 이러한 표본은 이전에 보지 못한 객체, 알려지지 않은 결함 유형, 상당히 다른 운영 조건을 나타낼 수 있다. 분포 외 탐지(Out-of-Distribution Detection)와 불확실성 추정(Uncertainty Estimation)은 이러한 사례를 식별하고 시스템이 익숙하지 않은 입력을 확신에 찬 인식 결과로 처리하는 것을 방지하는 데 도움을 줄 수 있다.

실제 시스템에서 도메인 적응은 일회성 학습 작업이 아니라 지속적인 모델 유지 관리(Model Maintenance) 과정으로 다루어야 한다. 배포 이후에도 카메라, 생산 장비, 환경 조건, 운영 절차의 변화는 새로운 형태의 도메인 이동을 발생시킬 수 있다. 입력 분포(Input Distribution), 예측 신뢰도(Prediction Confidence), 오류 패턴(Error Pattern), 모델 성능을 모니터링하면 추가적인 적응이 필요한 시점을 조기에 파악할 수 있다.

도메인 적응은 궁극적으로 개발 환경과 배포 환경 사이에서 시각적 데이터 분포가 변화하더라도 컴퓨터 비전 시스템이 신뢰성 있는 성능을 유지할 수 있도록 한다. 특징 정렬, 적대적 학습, 이미지 변환, 의사 레이블링, 대상 도메인 미세 조정을 결합함으로써 엔지니어는 단일 학습 환경에 대한 의존도를 줄일 수 있다. 핵심 과제는 정확하고 강건한 지각(Accurate and Robust Perception)에 필요한 의미론적 정보와 결정 경계(Decision Boundary)를 보존하면서 새로운 시각적 조건에 표현을 적응시키는 것이다.

## 08.07 Small Dataset Strategies [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Small dataset learning is one of the most important challenges in practical computer vision because collecting and annotating large quantities of high-quality images can require substantial time, financial resources, and specialized expertise. Many industrial, medical, agricultural, and robotic applications operate with only a limited number of labeled examples. Small dataset strategies therefore focus on maximizing the learning value of available data while reducing overfitting, improving generalization, and maintaining reliable model performance under limited supervision.

The central difficulty of training deep neural networks with small datasets is the imbalance between model capacity and available training information. Modern convolutional neural networks (CNNs) may contain millions of trainable parameters, while a small dataset may provide only hundreds or thousands of labeled images. Under these conditions, a model can memorize individual training examples instead of learning general visual patterns. This often produces high training accuracy but significantly lower validation and test performance.

Overfitting is particularly severe when the training dataset does not adequately represent the variability of the target environment. A model may learn to associate a particular background, camera position, illumination condition, or image artifact with a target category. When new images contain different visual conditions, these learned associations may no longer be valid. Small dataset strategies must therefore improve the diversity and representativeness of training information rather than simply increasing the number of optimization iterations.

Transfer learning is one of the most effective starting points for small dataset computer vision. A pretrained CNN has already learned useful visual representations from a large source dataset. Instead of learning all convolutional filters from random initialization, the model reuses these representations and adapts only the components necessary for the target task. This reduces the amount of target-domain data required to establish useful visual recognition capabilities.

Feature extractor mode is particularly useful when the target dataset is extremely small and visually similar to the source dataset. In this configuration, the pretrained backbone remains frozen while a new classification head is trained using the available target images. Because only a relatively small number of parameters are optimized, the risk of overfitting can be reduced. This strategy also decreases training time and memory requirements.

Partial fine-tuning provides an alternative when the pretrained representations do not fully capture target-specific characteristics. Earlier convolutional layers can remain frozen while selected deeper layers and the replacement classifier are trained. This allows the network to preserve general visual features while adapting higher-level representations. The number of unfrozen layers should be determined through validation experiments rather than assumed in advance.

Full fine-tuning may be appropriate when the target domain differs substantially from the source domain, but it requires additional precautions with limited data. Updating all network parameters increases the model\'s ability to specialize, but it also increases the number of opportunities for memorization. Smaller learning rates, stronger regularization, careful checkpoint selection, and early stopping are particularly important in this situation.

Data augmentation is another fundamental strategy for small dataset learning. It generates additional training variations by transforming existing images while preserving their semantic labels. Common transformations include horizontal flipping, rotation, cropping, translation, scaling, brightness adjustment, contrast modification, and color variation. These transformations expose the model to a broader range of visual conditions and reduce excessive dependence on the exact appearance of individual training images.

Augmentation policies must reflect the physical and semantic properties of the target application. Horizontal flipping may be appropriate for general object recognition but inappropriate when left-right orientation carries important meaning. Rotation can improve robustness when objects may appear at different angles, but excessive rotation may generate unrealistic samples. Similarly, color transformations should be restricted when color itself is an essential classification feature.

Random cropping and resizing can improve robustness to changes in object position and scale. However, aggressive cropping may remove important regions or alter the visual evidence required for classification. For small objects, industrial defects, or fine-grained recognition tasks, preserving sufficient spatial detail is particularly important. Augmentation should therefore be designed around the actual information required to distinguish the target categories.

Color augmentation can help models become less sensitive to changes in illumination, white balance, exposure, and camera characteristics. Brightness, contrast, saturation, and hue adjustments can simulate variations that occur during real image acquisition. Nevertheless, these transformations should not destroy meaningful visual differences. For example, an industrial inspection model that identifies defects through subtle discoloration requires carefully controlled color augmentation.

Geometric augmentation is useful when the target application involves varying object positions, orientations, and viewing angles. Translation, rotation, scaling, and perspective transformations can provide additional spatial diversity. In robotic perception, these transformations may help a model generalize across camera viewpoints and object placements. The transformation range should remain consistent with the physical conditions expected during deployment.

Advanced augmentation techniques can further improve learning from limited data. Mixup combines two training images and their labels through weighted interpolation, encouraging smoother decision boundaries. CutMix replaces a region of one image with a region from another image and adjusts the associated labels according to the relative image areas. These methods can reduce overconfidence and improve generalization, although their effectiveness depends on the task and the semantic relationship between image regions.

Random Erasing introduces localized occlusions by replacing selected image regions with random values or predefined patterns. This encourages the model to recognize objects using multiple visual cues rather than relying on a single distinctive region. It can be useful when objects may be partially obstructed during deployment. However, excessive occlusion may remove the only evidence necessary to distinguish certain defect categories or small objects.

Synthetic data generation can increase the effective size and diversity of a small training dataset. Computer graphics, simulation, procedural rendering, and generative models can produce additional images under controlled conditions. In industrial computer vision, synthetic images can represent different defect shapes, object orientations, lighting configurations, and background conditions. This is particularly valuable when real defective samples are rare or expensive to collect.

Synthetic data should not automatically be treated as equivalent to real observations. Differences in texture, reflections, material properties, sensor noise, and rendering quality can create a synthetic-to-real domain gap. A model trained primarily on synthetic images may learn artificial visual patterns that do not appear in actual production environments. Combining synthetic samples with representative real images and validating performance on real-world data is therefore essential.

Generative models can also support data augmentation by producing additional samples that resemble the target distribution. Generative adversarial networks and diffusion models can generate images with different appearances, backgrounds, and object configurations. However, generated images may contain unrealistic structures or incorrect semantic details. Their quality should be assessed before inclusion in training, especially in applications where small visual differences determine the target label.

Class imbalance is a common problem in small datasets. Some categories may contain many examples while others have only a few. A model trained using the original distribution may become biased toward frequently occurring categories, resulting in poor recognition of rare but important classes. This problem is especially serious in industrial defect detection, where normal products are abundant but defective products may be uncommon.

Class-balanced sampling can reduce the influence of uneven category frequencies during training. Instead of selecting images according to their original proportions, the training pipeline can sample categories more uniformly. Oversampling increases the frequency of minority-class examples, while undersampling reduces the contribution of dominant categories. These approaches should be applied carefully because excessive oversampling may cause the model to repeatedly memorize a small number of minority examples.

Weighted loss functions provide another way to address class imbalance. Each category receives a weight that reflects its importance or frequency, allowing errors involving minority classes to contribute more strongly to the optimization objective. Focal loss further emphasizes difficult examples by reducing the relative contribution of easily classified samples. The weighting strategy should be evaluated carefully because excessive emphasis on rare categories can increase false positives.

Stratified dataset splitting is essential when working with small datasets. Training, validation, and test partitions should preserve representative class distributions whenever possible. Random splitting without considering category frequencies may produce validation or test sets that contain very few examples from important classes. This makes evaluation unstable and can lead to misleading conclusions about model performance.

Data leakage must be avoided during dataset preparation. Images originating from the same physical object, production batch, patient, video sequence, or recording session should not be distributed carelessly across training and test partitions. If highly correlated samples appear in multiple partitions, the model may appear to generalize successfully even though it has effectively encountered nearly identical examples during training. Group-based splitting can reduce this risk.

Cross-validation can provide more reliable estimates when the dataset is extremely small. In k-fold cross-validation, the dataset is divided into several subsets, and each subset is used as a validation partition in a different training run. Performance is then aggregated across the folds. This reduces dependence on a single random split, although it increases computational cost and does not replace the need for an independent final test dataset.

Repeated experiments with different random seeds can also reveal the stability of small dataset training. Two experiments using identical architectures and hyperparameters may produce different results because of initialization, sample ordering, augmentation randomness, and stochastic optimization. Reporting mean performance and variation across repeated runs provides a more reliable assessment than presenting only the best result.

Regularization is particularly important when the number of training examples is limited. Weight decay discourages excessively large parameter values, while dropout reduces dependence on individual activations. Label smoothing prevents the model from becoming excessively confident in its training predictions. These methods can improve generalization, although their strengths should be adjusted according to the model architecture and available data.

Early stopping helps prevent the model from continuing to optimize after validation performance begins to deteriorate. Training loss may continue decreasing while validation loss increases, indicating that the network is increasingly memorizing the training examples. Saving the checkpoint with the best validation performance is generally preferable to automatically using the final training epoch.

Model complexity should also be matched to the available dataset. A very large network may have more representational capacity than the available examples can support. Smaller architectures, reduced classifier head dimensions, global average pooling, and parameter-efficient adaptation can help control the number of trainable parameters. However, reducing model size excessively may also remove the capacity needed to recognize subtle visual differences.

Few-shot learning provides specialized methods for learning new categories from only a handful of labeled examples. Rather than relying exclusively on conventional supervised training, few-shot approaches attempt to learn transferable relationships between examples. Prototypical networks, matching networks, and relation networks are representative methods that compare new samples with learned class representations or support examples.

Metric learning can be particularly useful when the objective is to distinguish visually similar categories with limited examples. The model learns an embedding space in which samples from the same category are positioned close together, while samples from different categories are separated. Contrastive loss and triplet loss are commonly used to optimize these relationships. A new class can then be recognized by comparing its embedding with a small collection of labeled reference examples.

Self-supervised learning can reduce dependence on manually labeled images by learning useful visual representations from unlabeled data. Pretext tasks and contrastive learning methods encourage the network to identify structural relationships between different views of the same image or distinguish related and unrelated samples. The resulting pretrained representation can subsequently be adapted to a small labeled target dataset.

Semi-supervised learning combines a limited labeled dataset with a larger collection of unlabeled images. The model uses labeled examples for direct supervision while exploiting unlabeled samples through pseudo-labeling, consistency regularization, or teacher-student training. This approach can be highly effective when images are inexpensive to collect but expert annotation requires substantial effort.

Active learning can further reduce annotation costs by selecting the most informative images for human labeling. Instead of annotating randomly selected samples, the system identifies images that are uncertain, representative of underexplored regions, or likely to improve decision boundaries. Uncertainty sampling, diversity-based selection, and query-by-committee are common strategies. The selected images are then annotated and incorporated into subsequent training iterations.

In industrial inspection, active learning can prioritize rare defect patterns that the current model cannot classify confidently. Engineers can review uncertain images, add reliable annotations, and retrain the model using the expanded dataset. This creates an iterative improvement process in which annotation resources are concentrated on samples with the greatest potential learning value.

Small dataset strategies must also consider image acquisition quality. When only a limited number of images are available, inconsistent camera settings, unstable illumination, motion blur, and incorrect focus can have a disproportionate impact on model learning. Standardizing acquisition procedures and collecting representative images across expected operating conditions can improve the quality of the available training information.

In robotic vision, small datasets may result from limited access to real operational environments or the difficulty of collecting images under every possible condition. Simulation, domain randomization, pretrained visual backbones, and targeted real-world data collection can be combined to improve robustness. The objective is not simply to increase image count but to cover the environmental variations that materially affect perception.

Evaluation of small dataset models requires particular care because a small test set can produce highly variable performance estimates. Accuracy alone may hide failures in rare categories. Precision, recall, F1-score, confusion matrices, and class-specific evaluation provide a more complete picture. Confidence calibration and uncertainty estimation can also help determine whether the model should make an automatic prediction or request human review.

The selection of an appropriate small dataset strategy depends on the application, data availability, computational resources, and consequences of prediction errors. Transfer learning and augmentation provide practical starting points, while semi-supervised learning, active learning, synthetic data generation, and few-shot learning offer additional capabilities. These techniques can be combined, but their individual contributions should be evaluated through controlled experiments.

Small dataset learning ultimately requires a disciplined approach to data quality, representation reuse, model complexity, and validation. The most effective strategy is rarely a single technique. Instead, reliable performance emerges from combining pretrained models, carefully designed augmentation, representative dataset splitting, appropriate regularization, balanced training, and systematic evaluation. The objective is to extract the maximum amount of generalizable visual knowledge from limited examples while ensuring that the resulting model remains dependable under real deployment conditions.

소규모 데이터셋 학습(Small Dataset Learning)은 대량의 고품질 이미지를 수집하고 주석을 지정하는 데 상당한 시간, 재정적 자원, 전문 지식이 필요하기 때문에 실제 컴퓨터 비전(Computer Vision)에서 가장 중요한 과제 중 하나이다. 많은 산업, 의료, 농업, 로봇 응용 분야는 제한된 수의 레이블이 지정된 이미지로 운영된다. 따라서 소규모 데이터셋 전략(Small Dataset Strategy)은 과적합(Overfitting)을 줄이고 일반화(Generalization)를 향상시키며 제한된 지도 학습 환경에서도 신뢰성 있는 모델 성능을 유지하면서 사용 가능한 데이터의 학습 가치를 극대화하는 데 초점을 맞춘다.

소규모 데이터셋으로 심층 신경망(Deep Neural Network)을 학습할 때 발생하는 핵심적인 어려움은 모델 용량(Model Capacity)과 사용 가능한 학습 정보 사이의 불균형이다. 최신 합성곱 신경망(Convolutional Neural Network, CNN)은 수백만 개의 학습 가능한 매개변수(Trainable Parameter)를 포함할 수 있지만, 소규모 데이터셋은 수백 장 또는 수천 장의 레이블이 지정된 이미지만 제공할 수 있다. 이러한 조건에서는 모델이 일반적인 시각 패턴을 학습하는 대신 개별 학습 표본을 암기할 수 있다. 그 결과 학습 정확도(Training Accuracy)는 높지만 검증 및 테스트 성능(Validation and Test Performance)은 현저히 낮아질 수 있다.

학습 데이터셋이 대상 환경의 다양성을 충분히 대표하지 못하면 과적합은 특히 심각해진다. 모델은 특정 배경, 카메라 위치, 조명 조건, 이미지 인공물(Image Artifact)을 대상 범주와 연관된 특징으로 학습할 수 있다. 새로운 이미지가 다른 시각적 조건을 포함하면 이러한 학습된 연관 관계는 더 이상 유효하지 않을 수 있다. 따라서 소규모 데이터셋 전략은 단순히 최적화 반복 횟수를 증가시키는 것이 아니라 학습 정보의 다양성과 대표성을 향상시켜야 한다.

전이 학습(Transfer Learning)은 소규모 데이터셋 컴퓨터 비전을 위한 가장 효과적인 출발점 중 하나이다. 사전 학습된 CNN은 이미 대규모 원천 데이터셋(Source Dataset)을 통해 유용한 시각적 표현(Visual Representation)을 학습했다. 모든 합성곱 필터(Convolutional Filter)를 무작위 초기화(Random Initialization) 상태에서 학습하는 대신 기존 표현을 재사용하고 대상 작업(Target Task)에 필요한 구성 요소만 적응시킬 수 있다. 이를 통해 유용한 시각 인식 능력을 확보하는 데 필요한 대상 도메인 데이터(Target-Domain Data)의 양을 줄일 수 있다.

특징 추출기 모드(Feature Extractor Mode)는 대상 데이터셋이 매우 작고 원천 데이터셋과 시각적으로 유사한 경우에 특히 유용하다. 이 구성에서는 사전 학습된 백본(Pretrained Backbone)을 동결하고 새로운 분류기 헤드(Classification Head)만 사용 가능한 대상 이미지로 학습한다. 상대적으로 적은 수의 매개변수만 최적화하므로 과적합 위험을 줄일 수 있다. 또한 학습 시간과 메모리 요구사항도 감소시킬 수 있다.

부분 미세 조정(Partial Fine-Tuning)은 사전 학습된 표현이 대상 도메인의 특성을 충분히 포착하지 못하는 경우 사용할 수 있는 대안이다. 초기 합성곱 계층(Early Convolutional Layer)은 동결된 상태로 유지하면서 선택된 심층 계층과 교체된 분류기를 학습할 수 있다. 이를 통해 신경망은 일반적인 시각 특징을 보존하면서 고수준 표현을 적응시킬 수 있다. 동결 해제할 계층의 수는 사전에 임의로 결정하기보다 검증 실험(Validation Experiment)을 통해 결정해야 한다.

전체 미세 조정(Full Fine-Tuning)은 대상 도메인이 원천 도메인과 상당히 다른 경우 적절할 수 있지만, 제한된 데이터에서는 추가적인 주의가 필요하다. 모든 신경망 매개변수를 갱신하면 모델의 특화 능력은 증가하지만 표본을 암기할 가능성도 함께 높아진다. 이러한 상황에서는 더 작은 학습률(Smaller Learning Rate), 강력한 정규화(Regularization), 신중한 체크포인트 선택(Checkpoint Selection), 조기 종료(Early Stopping)가 특히 중요하다.

데이터 증강(Data Augmentation)은 소규모 데이터셋 학습을 위한 또 다른 핵심 전략이다. 데이터 증강은 의미론적 레이블(Semantic Label)을 보존하면서 기존 이미지를 변환하여 추가적인 학습 표본을 생성한다. 일반적인 변환에는 수평 반전(Horizontal Flipping), 회전(Rotation), 자르기(Cropping), 이동(Translation), 크기 조정(Scaling), 밝기 조정(Brightness Adjustment), 대비 수정(Contrast Modification), 색상 변화(Color Variation)가 포함된다. 이러한 변환은 모델이 더욱 다양한 시각적 조건을 경험하도록 하며 개별 학습 이미지의 정확한 외형에 과도하게 의존하는 것을 줄인다.

증강 정책(Augmentation Policy)은 대상 응용 분야의 물리적 및 의미론적 특성을 반영해야 한다. 수평 반전은 일반적인 객체 인식(Object Recognition)에서는 적절할 수 있지만 좌우 방향 자체가 중요한 의미를 갖는 경우에는 적합하지 않을 수 있다. 객체가 다양한 각도로 나타날 수 있다면 회전은 강건성(Robustness)을 향상시킬 수 있지만 과도한 회전은 비현실적인 표본을 생성할 수 있다. 마찬가지로 색상 자체가 중요한 분류 특징(Classification Feature)인 경우 색상 변환을 제한해야 한다.

무작위 자르기(Random Cropping)와 크기 조정(Resizing)은 객체 위치와 크기의 변화에 대한 강건성을 향상시킬 수 있다. 그러나 지나치게 공격적인 자르기는 중요한 영역을 제거하거나 분류에 필요한 시각적 증거를 변경할 수 있다. 소형 객체, 산업용 결함(Industrial Defect), 세밀한 분류(Fine-Grained Recognition) 작업에서는 충분한 공간적 세부 정보(Spatial Detail)를 보존하는 것이 특히 중요하다. 따라서 증강은 대상 범주를 구분하는 데 실제로 필요한 정보를 중심으로 설계해야 한다.

색상 증강(Color Augmentation)은 모델이 조명, 화이트 밸런스(White Balance), 노출(Exposure), 카메라 특성의 변화에 덜 민감하도록 하는 데 도움을 줄 수 있다. 밝기, 대비, 채도(Saturation), 색조(Hue) 조정은 실제 이미지 획득 과정에서 발생하는 변화를 모사할 수 있다. 그러나 이러한 변환이 의미 있는 시각적 차이를 제거해서는 안 된다. 예를 들어 미세한 변색을 통해 결함을 식별하는 산업 검사 모델에서는 색상 증강을 신중하게 제어해야 한다.

기하학적 증강(Geometric Augmentation)은 대상 응용 분야에서 객체의 위치, 방향, 관측 각도가 달라지는 경우 유용하다. 이동, 회전, 크기 조정, 원근 변환(Perspective Transformation)은 추가적인 공간적 다양성을 제공할 수 있다. 로봇 지각(Robotic Perception)에서는 이러한 변환이 서로 다른 카메라 관측 시점(Camera Viewpoint)과 객체 배치에 대한 일반화에 도움을 줄 수 있다. 변환 범위는 실제 배포 환경에서 예상되는 물리적 조건과 일치해야 한다.

고급 증강 기법(Advanced Augmentation Technique)은 제한된 데이터로부터 학습하는 성능을 더욱 향상시킬 수 있다. 믹스업(Mixup)은 두 학습 이미지와 해당 레이블을 가중 보간(Weighted Interpolation) 방식으로 결합하여 더욱 부드러운 결정 경계(Smoother Decision Boundary)를 학습하도록 유도한다. 컷믹스(CutMix)는 한 이미지의 특정 영역을 다른 이미지의 영역으로 대체하고 상대적인 이미지 면적에 따라 관련 레이블을 조정한다. 이러한 방법은 과도한 확신을 줄이고 일반화를 향상시킬 수 있지만, 효과는 작업의 특성과 이미지 영역 사이의 의미론적 관계에 따라 달라진다.

랜덤 지우기(Random Erasing)는 선택된 이미지 영역을 무작위 값이나 사전에 정의된 패턴으로 대체하여 국소적인 가림 현상(Local Occlusion)을 도입한다. 이를 통해 모델은 하나의 뚜렷한 영역에 의존하는 대신 여러 시각적 단서를 사용하여 객체를 인식하도록 학습한다. 배포 환경에서 객체가 부분적으로 가려질 수 있는 경우 유용하다. 그러나 과도한 가림은 특정 결함 범주나 소형 객체를 구분하는 데 필요한 유일한 증거를 제거할 수 있다.

합성 데이터 생성(Synthetic Data Generation)은 소규모 학습 데이터셋의 실질적인 규모와 다양성을 증가시킬 수 있다. 컴퓨터 그래픽스(Computer Graphics), 시뮬레이션(Simulation), 절차적 렌더링(Procedural Rendering), 생성 모델(Generative Model)을 통해 통제된 조건에서 추가 이미지를 생성할 수 있다. 산업용 컴퓨터 비전에서는 서로 다른 결함 형상, 객체 방향, 조명 구성, 배경 조건을 표현하는 합성 이미지를 생성할 수 있다. 실제 결함 표본이 드물거나 수집 비용이 높은 경우 특히 유용하다.

합성 데이터를 실제 관측 데이터와 자동으로 동일하게 취급해서는 안 된다. 질감, 반사, 재료 특성, 센서 잡음, 렌더링 품질의 차이는 합성-실제 도메인 격차(Synthetic-to-Real Domain Gap)를 발생시킬 수 있다. 주로 합성 이미지로 학습된 모델은 실제 생산 환경에 존재하지 않는 인공적인 시각 패턴을 학습할 수 있다. 따라서 합성 표본을 대표성 있는 실제 이미지와 결합하고 실제 환경 데이터에서 성능을 검증하는 것이 필수적이다.

생성 모델(Generative Model)은 대상 데이터 분포(Target Data Distribution)와 유사한 추가 표본을 생성하여 데이터 증강을 지원할 수도 있다. 생성적 적대 신경망(Generative Adversarial Network, GAN)과 확산 모델(Diffusion Model)은 서로 다른 외형, 배경, 객체 구성을 가진 이미지를 생성할 수 있다. 그러나 생성된 이미지에는 비현실적인 구조나 잘못된 의미론적 세부 정보가 포함될 수 있다. 특히 작은 시각적 차이가 대상 레이블을 결정하는 응용 분야에서는 학습에 포함하기 전에 이미지 품질을 평가해야 한다.

클래스 불균형(Class Imbalance)은 소규모 데이터셋에서 흔히 발생하는 문제이다. 일부 범주에는 많은 표본이 포함되어 있지만 다른 범주에는 극히 적은 표본만 존재할 수 있다. 원래 데이터 분포를 그대로 사용하여 학습하면 모델이 빈번하게 등장하는 범주에 편향되어 드물지만 중요한 클래스를 제대로 인식하지 못할 수 있다. 정상 제품은 풍부하지만 결함 제품은 드물게 나타나는 산업용 결함 검출(Industrial Defect Detection)에서는 이러한 문제가 특히 심각하다.

클래스 균형 샘플링(Class-Balanced Sampling)은 학습 과정에서 불균형한 범주 빈도의 영향을 줄일 수 있다. 원래 분포에 따라 이미지를 선택하는 대신 범주를 더욱 균등하게 샘플링하도록 학습 파이프라인(Training Pipeline)을 구성할 수 있다. 오버샘플링(Oversampling)은 소수 클래스 표본의 선택 빈도를 높이고, 언더샘플링(Undersampling)은 다수 클래스의 기여도를 감소시킨다. 그러나 과도한 오버샘플링은 소수 클래스의 적은 표본을 모델이 반복적으로 암기하도록 만들 수 있으므로 신중하게 적용해야 한다.

가중 손실 함수(Weighted Loss Function)는 클래스 불균형을 해결하는 또 다른 방법이다. 각 범주에 해당 범주의 중요도나 빈도를 반영하는 가중치를 부여하여 소수 클래스와 관련된 오류가 최적화 목표에 더 큰 영향을 미치도록 한다. 포컬 손실(Focal Loss)은 쉽게 분류되는 표본의 상대적인 기여도를 줄여 어려운 표본에 더욱 집중하도록 한다. 지나치게 높은 가중치는 드문 범주에 대한 거짓 양성(False Positive)을 증가시킬 수 있으므로 가중치 전략을 신중하게 평가해야 한다.

소규모 데이터셋에서는 계층화 데이터셋 분할(Stratified Dataset Splitting)이 필수적이다. 학습, 검증, 테스트 분할은 가능한 한 대표적인 클래스 분포를 유지해야 한다. 범주 빈도를 고려하지 않은 무작위 분할(Random Splitting)은 중요한 클래스의 표본이 검증 또는 테스트 데이터셋에 거의 포함되지 않는 상황을 초래할 수 있다. 이는 평가 결과를 불안정하게 만들고 모델 성능에 대해 잘못된 결론을 내리도록 할 수 있다.

데이터셋 준비 과정에서는 데이터 누수(Data Leakage)를 방지해야 한다. 동일한 실제 객체, 생산 배치(Production Batch), 환자, 비디오 시퀀스(Video Sequence), 녹화 세션(Recording Session)에서 생성된 이미지가 학습과 테스트 분할에 부주의하게 나뉘어 포함되어서는 안 된다. 서로 높은 상관관계를 가진 표본이 여러 분할에 동시에 포함되면 모델은 사실상 학습 과정에서 거의 동일한 이미지를 경험했음에도 성공적으로 일반화하는 것처럼 보일 수 있다. 그룹 기반 분할(Group-Based Splitting)은 이러한 위험을 줄일 수 있다.

데이터셋이 극도로 작은 경우 교차 검증(Cross-Validation)은 더욱 신뢰성 있는 성능 추정값을 제공할 수 있다. K-겹 교차 검증(K-Fold Cross-Validation)에서는 데이터셋을 여러 부분으로 나누고 각 부분을 서로 다른 학습 실행에서 검증 데이터로 사용한다. 이후 각 분할에서 얻은 성능을 종합한다. 이를 통해 단일 무작위 분할에 대한 의존도를 줄일 수 있지만 계산 비용이 증가하며, 독립적인 최종 테스트 데이터셋(Independent Final Test Dataset)을 대체하지는 않는다.

서로 다른 무작위 시드(Random Seed)를 사용한 반복 실험은 소규모 데이터셋 학습의 안정성(Stability)을 파악하는 데도 도움을 줄 수 있다. 동일한 아키텍처와 하이퍼파라미터(Hyperparameter)를 사용하더라도 초기화, 표본 순서, 증강의 무작위성, 확률적 최적화(Stochastic Optimization)로 인해 실험 결과가 달라질 수 있다. 반복 실행에서 얻은 평균 성능과 변동성을 함께 보고하면 최상의 결과 하나만 제시하는 것보다 신뢰성 있는 평가가 가능하다.

학습 표본 수가 제한된 경우 정규화(Regularization)는 특히 중요하다. 가중치 감쇠(Weight Decay)는 지나치게 큰 매개변수 값이 형성되는 것을 억제하고, 드롭아웃(Dropout)은 개별 활성화 값에 대한 의존도를 줄인다. 레이블 평활화(Label Smoothing)는 모델이 학습 예측에 대해 지나치게 높은 확신을 갖지 않도록 한다. 이러한 방법은 일반화 성능을 향상시킬 수 있지만, 강도는 모델 아키텍처와 사용 가능한 데이터에 따라 조정해야 한다.

조기 종료(Early Stopping)는 검증 성능이 저하되기 시작한 이후에도 모델이 계속 최적화되는 것을 방지한다. 검증 손실이 증가하는 동안 학습 손실은 계속 감소할 수 있으며, 이는 신경망이 학습 표본을 점점 더 암기하고 있음을 나타낸다. 최종 학습 에포크(Final Training Epoch)의 가중치를 자동으로 사용하는 것보다 검증 성능이 가장 우수한 체크포인트(Best Validation Checkpoint)를 저장하는 것이 일반적으로 더 적절하다.

모델 복잡도(Model Complexity)도 사용 가능한 데이터셋 규모에 맞춰야 한다. 매우 큰 신경망은 사용 가능한 학습 표본이 뒷받침할 수 있는 수준보다 더 큰 표현 능력(Representational Capacity)을 가질 수 있다. 더 작은 아키텍처, 축소된 분류기 헤드 차원(Classifier Head Dimension), 전역 평균 풀링(Global Average Pooling), 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 학습 가능한 매개변수의 수를 제어하는 데 도움을 줄 수 있다. 그러나 모델 크기를 지나치게 줄이면 미세한 시각적 차이를 인식하는 데 필요한 능력도 함께 감소할 수 있다.

퓨샷 학습(Few-Shot Learning)은 소수의 레이블이 지정된 표본만으로 새로운 범주를 학습하기 위한 특화된 방법을 제공한다. 기존 지도 학습에만 의존하는 대신 표본 사이의 전이 가능한 관계(Transferable Relationship)를 학습하도록 설계된다. 프로토타입 네트워크(Prototypical Network), 매칭 네트워크(Matching Network), 관계 네트워크(Relation Network)는 학습된 클래스 표현(Class Representation) 또는 지원 표본(Support Example)과 새로운 표본을 비교하는 대표적인 방법이다.

메트릭 학습(Metric Learning)은 제한된 표본으로 시각적으로 유사한 범주를 구분해야 하는 경우 특히 유용하다. 동일한 범주에 속하는 표본은 서로 가까이 위치하고 서로 다른 범주에 속하는 표본은 멀리 떨어지도록 임베딩 공간(Embedding Space)을 학습한다. 대조 손실(Contrastive Loss)과 트리플릿 손실(Triplet Loss)은 이러한 관계를 최적화하는 데 일반적으로 사용된다. 이후 새로운 클래스는 소수의 레이블이 지정된 기준 표본(Labeled Reference Sample)과 해당 임베딩을 비교하여 인식할 수 있다.

자기 지도 학습(Self-Supervised Learning)은 레이블이 없는 데이터로부터 유용한 시각적 표현을 학습함으로써 수동으로 레이블을 지정한 이미지에 대한 의존도를 줄일 수 있다. 사전 과제(Pretext Task)와 대조 학습(Contrastive Learning) 방법은 동일한 이미지의 서로 다른 관측 간 구조적 관계를 식별하거나 관련 표본과 관련 없는 표본을 구분하도록 신경망을 학습시킨다. 이렇게 사전 학습된 표현은 이후 소규모 레이블 대상 데이터셋(Small Labeled Target Dataset)에 적응시킬 수 있다.

준지도 학습(Semi-Supervised Learning)은 제한된 레이블 데이터셋과 더 큰 규모의 레이블이 없는 이미지 집합을 결합한다. 모델은 레이블이 지정된 표본을 직접적인 지도 학습에 사용하면서 의사 레이블링(Pseudo-Labeling), 일관성 정규화(Consistency Regularization), 교사-학생 학습(Teacher-Student Training)을 통해 레이블이 없는 표본도 활용한다. 이미지는 수집하기 쉽지만 전문가의 주석 작업에는 상당한 노력이 필요한 경우 매우 효과적인 접근 방식이 될 수 있다.

능동 학습(Active Learning)은 사람이 레이블을 지정해야 하는 가장 유익한 이미지를 선택함으로써 주석 비용(Annotation Cost)을 추가로 줄일 수 있다. 무작위로 선택된 표본에 주석을 지정하는 대신 시스템은 불확실성이 높거나, 충분히 탐색되지 않은 영역을 대표하거나, 결정 경계(Decision Boundary)를 개선할 가능성이 높은 이미지를 식별한다. 불확실성 샘플링(Uncertainty Sampling), 다양성 기반 선택(Diversity-Based Selection), 위원회 기반 질의(Query-by-Committee)는 일반적인 전략이다. 선택된 이미지는 주석 작업을 거친 후 후속 학습 반복에 포함된다.

산업 검사(Industrial Inspection)에서는 현재 모델이 확신 있게 분류하지 못하는 희귀 결함 패턴(Rare Defect Pattern)을 능동 학습으로 우선 선택할 수 있다. 엔지니어는 불확실한 이미지를 검토하고 신뢰성 있는 주석을 추가한 후 확장된 데이터셋으로 모델을 재학습할 수 있다. 이를 통해 주석 자원을 학습 가치가 가장 높은 표본에 집중하는 반복적인 개선 과정(Iterative Improvement Process)을 구축할 수 있다.

소규모 데이터셋 전략은 이미지 획득 품질(Image Acquisition Quality)도 고려해야 한다. 사용 가능한 이미지가 제한적일 때 일관되지 않은 카메라 설정, 불안정한 조명, 움직임 흐림(Motion Blur), 부정확한 초점은 모델 학습에 불균형적으로 큰 영향을 미칠 수 있다. 이미지 획득 절차를 표준화하고 예상되는 운영 조건 전반에서 대표성 있는 이미지를 수집하면 사용 가능한 학습 정보의 품질을 향상시킬 수 있다.

로봇 비전(Robotic Vision)에서는 실제 운영 환경에 접근할 기회가 제한적이거나 모든 가능한 조건에서 이미지를 수집하기 어렵기 때문에 소규모 데이터셋이 발생할 수 있다. 시뮬레이션, 도메인 무작위화(Domain Randomization), 사전 학습된 시각 백본(Pretrained Visual Backbone), 실제 환경에서의 표적 데이터 수집(Targeted Data Collection)을 결합하여 강건성을 향상시킬 수 있다. 목표는 단순히 이미지 수를 늘리는 것이 아니라 지각 성능에 실질적인 영향을 미치는 환경적 변화를 포괄하는 것이다.

소규모 데이터셋 모델의 평가는 작은 테스트셋이 매우 변동성 높은 성능 추정값을 생성할 수 있으므로 특별한 주의가 필요하다. 정확도(Accuracy)만으로는 희귀 범주에서 발생하는 실패를 파악하지 못할 수 있다. 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 혼동 행렬(Confusion Matrix), 클래스별 평가(Class-Specific Evaluation)는 더욱 완전한 성능 정보를 제공한다. 신뢰도 보정(Confidence Calibration)과 불확실성 추정(Uncertainty Estimation)은 모델이 자동으로 예측해야 하는지 또는 사람의 검토를 요청해야 하는지 판단하는 데도 도움을 줄 수 있다.

적절한 소규모 데이터셋 전략의 선택은 응용 분야, 데이터 사용 가능성, 계산 자원, 예측 오류의 결과에 따라 달라진다. 전이 학습과 데이터 증강은 실용적인 출발점을 제공하며, 준지도 학습, 능동 학습, 합성 데이터 생성, 퓨샷 학습은 추가적인 기능을 제공한다. 이러한 기법은 서로 결합할 수 있지만 각각의 기여도는 통제된 실험(Controlled Experiment)을 통해 평가해야 한다.

소규모 데이터셋 학습은 궁극적으로 데이터 품질(Data Quality), 표현 재사용(Representation Reuse), 모델 복잡도, 검증에 대한 체계적인 접근을 요구한다. 가장 효과적인 전략은 단일 기법만으로 구성되는 경우가 드물다. 대신 사전 학습 모델(Pretrained Model), 신중하게 설계된 데이터 증강, 대표성 있는 데이터셋 분할, 적절한 정규화, 균형 잡힌 학습, 체계적인 평가를 결합할 때 신뢰성 있는 성능을 확보할 수 있다. 핵심 목표는 제한된 표본으로부터 일반화 가능한 시각적 지식(Generalizable Visual Knowledge)을 최대한 추출하면서 실제 배포 환경에서도 신뢰할 수 있는 모델을 구축하는 것이다.
