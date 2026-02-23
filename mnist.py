import kfp
from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics, ClassificationMetrics

# 1. Dataset Loading (Keras 대체: OpenML 사용)
@dsl.component(base_image='python:3.9', packages_to_install=['scikit-learn', 'numpy', 'pandas'])
def load_dataset(
    x_train_artifact: Output[Dataset],
    x_test_artifact: Output[Dataset],
    y_train_artifact: Output[Dataset],
    y_test_artifact: Output[Dataset]
):
    import numpy as np
    import os
    import shutil
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    print("Downloading MNIST dataset...")
    mnist = fetch_openml('mnist_784', version=1, parser='auto')
    X = mnist.data.to_numpy()
    y = mnist.target.to_numpy().astype(int)

    # Train / Test 분리
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)

    np.save("/tmp/x_train.npy", x_train)
    shutil.move("/tmp/x_train.npy", x_train_artifact.path)

    np.save("/tmp/y_train.npy", y_train)
    shutil.move("/tmp/y_train.npy", y_train_artifact.path)

    np.save("/tmp/x_test.npy", x_test)
    shutil.move("/tmp/x_test.npy", x_test_artifact.path)

    np.save("/tmp/y_test.npy", y_test)
    shutil.move("/tmp/y_test.npy", y_test_artifact.path)


# 2. Model Building (Keras Sequential 대체: Sklearn MLPClassifier)
@dsl.component(base_image='python:3.9', packages_to_install=['scikit-learn', 'joblib'])
def model_building(ml_model: Output[Model]):
    from sklearn.neural_network import MLPClassifier
    import joblib
    import os
    import shutil
    
    # Keras 코드와 동일하게 64, 32 노드의 은닉층 구성
    model = MLPClassifier(hidden_layer_sizes=(64, 32), solver='sgd', max_iter=1, random_state=42)
    
    tmp_path = "model.joblib"
    joblib.dump(model, tmp_path)
    shutil.move(tmp_path, ml_model.path)


# 3. Preprocessing (2D 이미지 변환 불필요 -> 스케일링만 진행)
@dsl.component(base_image='python:3.9', packages_to_install=['numpy'])
def preprocessing(
    metrics: Output[Metrics],
    x_train_processed: Output[Dataset],
    x_test_processed: Output[Dataset],
    x_train_artifact: Input[Dataset],
    x_test_artifact: Input[Dataset]
):
    import numpy as np
    import os
    import shutil
    
    x_train = np.load(x_train_artifact.path, allow_pickle=True)
    x_test = np.load(x_test_artifact.path, allow_pickle=True)

    # Scikit-learn 모델은 평탄화된 1D 배열(784)을 기대하므로 Reshape 작업 생략
    # 정규화(Normalization)만 수행
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    metrics.log_metric("Len x_train", x_train.shape[0])
    metrics.log_metric("Len x_test", x_test.shape[0])

    np.save("tmp_x_train.npy", x_train)
    shutil.move("tmp_x_train.npy", x_train_processed.path)

    np.save("tmp_x_test.npy", x_test)
    shutil.move("tmp_x_test.npy", x_test_processed.path)


# 4. Model Training (Sklearn 학습 적용)
@dsl.component(base_image='python:3.9', packages_to_install=['scikit-learn', 'numpy', 'joblib'])
def model_training(
    ml_model: Input[Model],
    x_train_processed: Input[Dataset],
    x_test_processed: Input[Dataset],
    y_train_artifact: Input[Dataset],
    y_test_artifact: Input[Dataset],
    hyperparameters: dict,
    metrics: Output[Metrics],
    classification_metrics: Output[ClassificationMetrics],
    model_trained: Output[Model]
):
    import numpy as np
    import joblib
    import os
    from sklearn.metrics import confusion_matrix, log_loss

    x_train = np.load(x_train_processed.path, allow_pickle=True)
    x_test = np.load(x_test_processed.path, allow_pickle=True)
    y_train = np.load(y_train_artifact.path, allow_pickle=True)
    y_test = np.load(y_test_artifact.path, allow_pickle=True)

    model = joblib.load(ml_model.path)

    # 하이퍼파라미터 주입
    lr = float(hyperparameters.get("lr", 0.001))
    no_epochs = int(hyperparameters.get("num_epochs", 20))
    model.set_params(learning_rate_init=lr, max_iter=no_epochs)

    # 모델 학습
    print("Training model...")
    model.fit(x_train, y_train)

    # 모델 평가
    y_predict = model.predict(x_test)
    y_prob = model.predict_proba(x_test)
    
    model_accuracy = model.score(x_test, y_test)
    model_loss = log_loss(y_test, y_prob)

    # Confusion Matrix 로깅
    cmatrix = confusion_matrix(y_test, y_predict).tolist()
    numbers_list = ['0','1','2','3','4','5','6','7','8','9']
    classification_metrics.log_confusion_matrix(numbers_list, cmatrix)

    metrics.log_metric("Test loss", model_loss)
    metrics.log_metric("Test accuracy", model_accuracy)

    # KFServing(KServe)를 위한 모델 저장 (KServe Sklearn은 디렉토리 안의 model.joblib 파일을 찾음)
    serving_path = os.path.join(model_trained.path, "1")
    os.makedirs(serving_path, exist_ok=True)
    joblib.dump(model, os.path.join(serving_path, "model.joblib"))


# 5. Model Serving (TFServing -> SKLearnSpec 변경)
@dsl.component(base_image='python:3.9', packages_to_install=['kserve==0.11.2', 'kubernetes'])
def model_serving(model_trained: Input[Model]):
    from kubernetes import client
    from kserve import KServeClient, constants, utils
    from kserve import V1beta1InferenceService, V1beta1InferenceServiceSpec, V1beta1PredictorSpec, V1beta1SKLearnSpec
    import time

    # KFP 아티팩트 경로 설정
    uri = model_trained.uri.replace("minio", "s3")
    uri = uri.rsplit("/", 2)[0] 

    namespace = utils.get_default_target_namespace()
    name = "digits-recognizer"
    api_version = constants.KSERVE_GROUP + '/v1beta1'

    isvc = V1beta1InferenceService(
        api_version=api_version,
        kind=constants.KSERVE_KIND,
        metadata=client.V1ObjectMeta(
            name=name, namespace=namespace, annotations={'sidecar.istio.io/inject':'false'}
        ),
        spec=V1beta1InferenceServiceSpec(
            predictor=V1beta1PredictorSpec(
                service_account_name="sa-minio-kserve",
                sklearn=V1beta1SKLearnSpec(storage_uri=uri)  # TensorFlow -> SKLearn 
            )
        )
    )

    KServe = KServeClient()

    try:
        KServe.delete(name=name, namespace=namespace)
        print("Deleted previous model")
    except:
        print("No previous model found to delete")
    time.sleep(10)

    KServe.create(isvc)
    print("SKLearn Inference Service Created!")


# 6. Pipeline 정의
@dsl.pipeline(name="mnist-classifier-dev", description="Detect digits with SKLearn")
def mnist_pipeline(hyperparameters: dict = {'lr': 0.01, 'num_epochs': 20}):
    load_task = load_dataset()
    
    build_task = model_building()
    
    prep_task = preprocessing(
        x_train_artifact=load_task.outputs['x_train_artifact'],
        x_test_artifact=load_task.outputs['x_test_artifact']
    )
    
    train_task = model_training(
        ml_model=build_task.outputs['ml_model'],
        x_train_processed=prep_task.outputs['x_train_processed'],
        x_test_processed=prep_task.outputs['x_test_processed'],
        y_train_artifact=load_task.outputs['y_train_artifact'],
        y_test_artifact=load_task.outputs['y_test_artifact'],
        hyperparameters=hyperparameters
    )
    
    serve_task = model_serving(
        model_trained=train_task.outputs['model_trained']
    )

# 컴파일 실행
if __name__ == '__main__':
    from kfp import compiler
    compiler.Compiler().compile(
        pipeline_func=mnist_pipeline,
        package_path='mnist-sklearn-pipeline-1.yaml'
    )