**Volume 20. Convolutional Neural Networks**

# 08. Transfer Learning in CV

## 08.00 Why Transfer Learning Works

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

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
