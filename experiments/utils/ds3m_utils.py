# %%
import warnings
import os
import numpy as np
import random
import pandas as pd
import time
import matplotlib
from pathlib import Path
import sys

HERE = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(HERE, ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)


CACHE_DIR = Path("cached_forecasts")
CACHE_DIR.mkdir(exist_ok=True)


from Deep_Switching_State_Space_Model.src.DSSSMCode import *
from Deep_Switching_State_Space_Model.src.utils import *
import torch.utils.data
import torch.utils
import torch

matplotlib.use("Agg")  # Set backend before importing pyplot
warnings.filterwarnings("ignore")


# %%
def load_ds3m_data(args):
    remove_mean = False
    remove_residual = False
    longterm = False
    bidirection = False

    if args.seed is not None:
        os.environ["PYTHONHASHSEED"] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # %%
    dataname = args.problem
    print(dataname)

    # Determine data directory and dataset identifier
    if hasattr(args, 'data_dir') and args.data_dir is not None:
        # Custom data directory (e.g., Deep_Switching_State_Space_Model/data/Toy_exp2_V1_0.5_V2_1.0)
        data_dir = args.data_dir
        # Extract dataset identifier from directory name
        dataset_id = os.path.basename(data_dir)
    else:
        # Default data directory
        data_dir = f"Deep_Switching_State_Space_Model/data/{dataname}"
        dataset_id = dataname

    print(f"Data directory: {data_dir}")
    print(f"Dataset ID: {dataset_id}")

    if dataname == "Toy" or dataset_id.startswith('Toy'):

        freq = 1
        test_len = 500
        timestep = 20
        predict_dim = 1

        x_dim = predict_dim  # Dimension of x
        y_dim = predict_dim  # Dimension of y #equal to predict_len
        h_dim = 10  # Dimension of the hidden states in RNN
        z_dim = 2  # Dimension of the latent variable z
        d_dim = 2  # Dimension of the latent variable d
        n_layers = 1  # Number of the layers of the RNN
        learning_rate = 1e-3  # Learning rate

        data_path = f"{data_dir}/simulation_data_nonlinear_y.csv"
        print(f"Loading data from: {data_path}")

        RawDataOriginal = pd.read_csv(data_path, header=None).values
        RawDataOriginal = RawDataOriginal.reshape(-1, 1, 1)

    # %%
    if dataname == "Sleep":

        freq = 1
        timestep = 200
        predict_dim = 1
        test_len = 1000 - timestep

        x_dim = predict_dim  # Dimension of x
        y_dim = predict_dim  # Dimension of y #equal to predict_len
        h_dim = 10  # Dimension of the hidden states in RNN
        z_dim = 1  # Dimension of the latent variable z
        d_dim = 2  # Dimension of the latent variable d
        n_layers = 1  # Number of the layers of the RNN
        learning_rate = 1e-3  # Learning rate
        dataset = pd.read_csv(
            "Deep_Switching_State_Space_Model/data/Sleep/b1.txt", sep=" ", header=None
        )
        chest = dataset.iloc[:, 1].values.reshape(-1, 1)
        train_data = chest[6200:7200, :]
        test_data = chest[5200:6200, :]
        RawDataOriginal = np.concatenate((train_data, test_data)).reshape(-1, 1, 1)
    # %%
    if dataname == "Unemployment":
        freq = 1
        test_len = 20 * 12
        timestep = 6
        predict_dim = 1

        x_dim = predict_dim  # Dimension of x
        y_dim = predict_dim  # Dimension of y #equal to predict_len
        h_dim = 10  # Dimension of the hidden states in RNN
        z_dim = 2  # Dimension of the latent variable z
        d_dim = 2  # Dimension of the latent variable d
        n_layers = 1  # Number of the layers of the RNN
        learning_rate = 1e-3  # Learning rate

        RawDataOriginal = (
            pd.read_csv(
                "Deep_Switching_State_Space_Model/data/Unemployment/UNRATE.csv",
                header=0,
            )
            .loc[:, "UNRATE"]
            .values
        )
        RawDataOriginal = RawDataOriginal.reshape(-1, 1, 1)
        torch.manual_seed(2)

    # %%
    if dataname == "Hangzhou":

        remove_mean = True
        bidirection = True

        freq = 108
        test_len = 5 * freq
        timestep = 12  # freq #freq*1
        predict_dim = 80

        # hyperparameters
        x_dim = predict_dim  # Dimension of x
        y_dim = predict_dim  # Dimension of y #equal to predict_len
        h_dim = predict_dim  # Dimension of the hidden states in RNN
        z_dim = 40  # int(predict_dim/2) # Dimension of the latent variable z
        d_dim = 2  # Dimension of the latent variable d
        n_layers = 1  # Number of the layers of the RNN
        learning_rate = 1e-3  # Learning rate

        from scipy.io import loadmat

        RawDataOriginal = loadmat(
            "Deep_Switching_State_Space_Model/data/Hangzhou/hangzhou.mat"
        )["tensor"].astype("float")
        RawDataOriginal = RawDataOriginal.transpose(1, 2, 0)
        RawDataOriginal.shape

    # %%
    if dataname == "Electricity":

        freq = 1
        timestep = 14
        predict_dim = 48
        test_len = 320
        DataPath = "Deep_Switching_State_Space_Model/data/Electricity/French_all.csv"

        x_dim = predict_dim  # Dimension of x
        y_dim = predict_dim  # Dimension of y #equal to predict_len
        h_dim = predict_dim  # Dimension of the hidden states in RNN
        z_dim = 10  # Dimension of the latent variable z
        d_dim = 2  # Dimension of the latent variable d
        n_layers = 1  # Number of the layers of the RNN
        learning_rate = 1e-3  # Learning rate

        RawDataOriginal = pd.read_csv(DataPath)
        RawDataOriginal = RawDataOriginal[RawDataOriginal["Date"] < "2019-12-31"]
        RawDataOriginal = RawDataOriginal["Load"].values
        RawDataOriginal = RawDataOriginal.reshape(-1, 1, predict_dim)

    # %%
    # %%
    if remove_mean:
        means = np.expand_dims(
            np.mean(RawDataOriginal[: -int(test_len / freq), :, :], axis=0), axis=0
        )
    else:
        means = 0
    RawData = RawDataOriginal - means

    RawData = RawData.reshape(-1, RawData.shape[2])
    data = RawData

    if remove_residual:
        trend = data[0:-1, :]
        data = data[1:, :] - trend

    # Split into train and test data
    # Dataset-specific fixes for alignment issues:
    # - Electricity: Use [(-test_len-timestep-1):-1] to fix -1 shift
    # - Other datasets: Use standard [-test_len - timestep :] indexing

    if dataname == "Unemployment":
        length = len(data) - test_len
        train_len = int(length)
        train_data = data[:train_len]
        valid_data = data[:train_len]
        test_data = data[-test_len - timestep :]

    elif dataname == "Sleep":
        train_len = 1000
        train_data = data[:train_len]
        valid_data = data[:train_len]
        test_data = data[-test_len - timestep :]
    elif dataname == "Electricity":
        # Special fix for Electricity: exclude last element to fix -1 alignment
        length = len(data) - test_len
        train_len = int(length * 0.75)
        valid_len = int(length * 0.25)

        train_data = data[:train_len]
        valid_data = data[train_len : train_len + valid_len]
        test_data = data[-test_len - timestep :]
    else:
        length = len(data) - test_len
        train_len = int(length * 0.75)
        valid_len = int(length * 0.25)

        train_data = data[:train_len]
        valid_data = data[train_len : train_len + valid_len]
        test_data = data[-test_len - timestep :]

    # %%
    # Normalize the dataset
    moments = normalize_moments(train_data)
    train_data = normalize_fit(train_data, moments)
    valid_data = normalize_fit(valid_data, moments)
    test_data = normalize_fit(test_data, moments)

    # Create training and test dataset
    trainX, trainY = create_dataset2(train_data, timestep)
    validX, validY = create_dataset2(valid_data, timestep)
    testX, testY = create_dataset2(test_data, timestep)

    trainX = np.transpose(trainX, (1, 0, 2))
    validX = np.transpose(validX, (1, 0, 2))
    testX = np.transpose(testX, (1, 0, 2))
    print("3D size(X):", trainX.shape, validX.shape, testX.shape)

    trainY = np.transpose(trainY, (1, 0, 2))
    validY = np.transpose(validY, (1, 0, 2))
    testY = np.transpose(testY, (1, 0, 2))
    print("3D size(Y):", trainY.shape, validY.shape, testY.shape)

    trainX = torch.from_numpy(trainX).float()
    validX = torch.from_numpy(validX).float()
    testX = torch.from_numpy(testX).float()
    trainY = torch.from_numpy(trainY).float()
    validY = torch.from_numpy(validY).float()
    testY = torch.from_numpy(testY).float()

    # %%
    # Use dataset_id for checkpoint directory (includes exp2 info if present)
    directoryBest = os.path.join(
        "Deep_Switching_State_Space_Model", "results", "checkpoints", dataset_id
    )
    figdirectory = os.path.join("figures")
    os.makedirs(directoryBest, exist_ok=True)
    os.makedirs(figdirectory, exist_ok=True)
    figdirectory = figdirectory + "/" + dataname + "_"

    # %%
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainX = trainX.to(device)
    validX = validX.to(device)
    testX = testX.to(device)
    trainY = trainY.to(device)
    validY = validY.to(device)
    testY = testY.to(device)

    # Set target_dim based on the dataset - default to 0 for single-dim, or predict_dim-1 for multi-dim
    # For Electricity with 48 dimensions, this would be 47
    target_dim = predict_dim - 1 if predict_dim > 1 else 0
    return {
        "trainX": trainX,
        "trainY": trainY,
        "validX": validX,
        "validY": validY,
        "testX": testX,
        "testY": testY,
        "RawDataOriginal": RawDataOriginal,
        "means": means,
        "moments": moments,
        "freq": freq,
        "timestep": timestep,
        "predict_dim": predict_dim,
        "test_len": test_len,
        "x_dim": x_dim,
        "y_dim": y_dim,
        "h_dim": h_dim,
        "z_dim": z_dim,
        "d_dim": d_dim,
        "n_layers": n_layers,
        "trend": trend if remove_residual else None,
        "device": device,
        "directoryBest": directoryBest,
        "figdirectory": figdirectory,
        "dataname": dataname,
        "remove_mean": remove_mean,
        "remove_residual": remove_residual,
        "longterm": longterm,
        "bidirection": bidirection,
        "data": data,
        "learning_rate": learning_rate,
        "target_dim": target_dim,
    }


# %%
# Training
start = time.time()


def forecast(
    model,
    testX,
    testY,
    moments,
    d_dim,
    means,
    trend,
    test_len,
    freq,
    RawDataOriginal,
    remove_mean=False,
    remove_residual=False,
    forecaststep=1,
    MC_S=200,
    dataname=None,
):

    forecast_MC, forecast_d_MC, forecast_z_MC = model._forecastingMultiStep(
        testX, testY, forecaststep, MC_S
    )

    if forecaststep == 1:
        all_testForecast = normalize_invert(
            forecast_MC.squeeze(1).transpose(1, 0, 2), moments
        )
    else:
        all_testForecast = normalize_invert(
            forecast_MC.squeeze(2).transpose(1, 0, 2), moments
        )

    testY_inversed = normalize_invert(testY.cpu().numpy().transpose(1, 0, 2), moments)
    size = testY_inversed.shape[0]

    counts = []
    for i in range(d_dim):
        counts.append(np.sum(forecast_d_MC[:, -1, :, :] == i, axis=0))
    counts = np.array(counts).reshape(d_dim, -1)      # (d_dim, T) — squeeze extra dims
    forecast_d_MC_argmax = np.argmax(counts, axis=0).reshape(-1)
    # Soft probabilities: fraction of MC samples assigned to each regime
    forecast_d_probs = (counts / MC_S).T              # (T, d_dim)

    if remove_mean:
        testForecast_mean = np.mean(all_testForecast, axis=1) + np.tile(
            means[0, :, :], (int(test_len / freq), 1)
        )
        testForecast_uq = np.quantile(all_testForecast, 0.95, axis=1) + np.tile(
            means[0, :, :], (int(test_len / freq), 1)
        )
        testForecast_lq = np.quantile(all_testForecast, 0.05, axis=1) + np.tile(
            means[0, :, :], (int(test_len / freq), 1)
        )
    elif remove_residual:
        # Residual reconstruction: diff[i] = orig[i+1] - orig[i], trend[i] = orig[i]
        # Model predicts diff at positions [-test_len:], so to reconstruct:
        #   orig[-test_len+j+1] = diff[-test_len+j] + trend[-test_len+j]
        # trend[-test_len:] gives orig[N-test_len-1 .. N-2], reconstructing
        # orig[N-test_len .. N-1] = the last test_len values of original data.
        trend_tail = trend[-test_len:, :]

        testForecast_mean = np.mean(all_testForecast, axis=1) + trend_tail
        testForecast_uq = (
            np.quantile(all_testForecast, 0.95, axis=1) + trend_tail
        )
        testForecast_lq = (
            np.quantile(all_testForecast, 0.05, axis=1) + trend_tail
        )
    else:
        testForecast_mean = np.mean(all_testForecast, axis=1)
        testForecast_uq = np.quantile(all_testForecast, 0.95, axis=1)
        testForecast_lq = np.quantile(all_testForecast, 0.05, axis=1)

    # Extract ground truth: last test_len values of original data.
    # For remove_residual datasets, predictions reconstruct orig[N-test_len .. N-1],
    # so GT must also be the last test_len values.
    testOriginal = RawDataOriginal[-int(test_len / freq) :, :, :].reshape(
        -1, RawDataOriginal.shape[2]
    )
    # print(testForecast_mean.shape, testOriginal.shape)

    # Evaluation results
    res = evaluation(testForecast_mean.T, testOriginal.T)

    return (
        res,
        testForecast_mean,
        testOriginal,
        size,
        forecast_d_MC_argmax,
        testForecast_uq,
        testForecast_lq,
        forecast_d_probs,
    )

def get_full_d_argmax(model, ds, forecaststep=1, MC_S=200):
    """
    Get d_argmax (regime indicators) for the entire dataset (train+valid+test).

    Parameters
    ----------
    model : DSSSM
        Trained DS3M model
    ds : dict
        Dataset dictionary from load_ds3m_data
    forecaststep : int
        Forecast horizon (typically 1)
    MC_S : int
        Number of Monte Carlo samples

    Returns
    -------
    d_argmax_full : np.ndarray, shape (N_total,)
        Regime indicators for full dataset (train+valid+test combined)
    """
    d_dim = ds["d_dim"]

    # Concatenate all splits
    X_full = torch.cat([ds["trainX"], ds["validX"], ds["testX"]], dim=1)  # (L, N_total, D)
    Y_full = torch.cat([ds["trainY"], ds["validY"], ds["testY"]], dim=1)  # (L, N_total, D)

    # Run forecasting to get regime indicators
    with torch.no_grad():
        forecast_MC, forecast_d_MC, forecast_z_MC = model._forecastingMultiStep(
            X_full, Y_full, forecaststep, MC_S
        )

    # Extract d_argmax (most likely regime at each timestep)
    forecast_d_MC_argmax = []
    for i in range(d_dim):
        forecast_d_MC_argmax.append(np.sum(forecast_d_MC[:, -1, :, :] == i, axis=0))
    d_argmax_full = np.argmax(np.array(forecast_d_MC_argmax), axis=0).reshape(-1)

    return d_argmax_full

# %%
# Reload the parameters
def load_ds3m_model(
    directoryBest,
    x_dim,
    y_dim,
    h_dim,
    z_dim,
    d_dim,
    n_layers,
    learning_rate,
    device,
    bidirection=False,
):
    # check if checkpoint exists. if not, load best.tar
    if os.path.exists(os.path.join(directoryBest, "checkpoint.tar")):
        PATH = os.path.join(directoryBest, "checkpoint.tar")
    else:
        PATH = os.path.join(directoryBest, "best.tar")

    model = DSSSM(x_dim, y_dim, h_dim, z_dim, d_dim, n_layers, device, bidirection).to(
        device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    checkpoint = torch.load(PATH, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint["epoch"]

    print("Epoch:", epoch)

    return model
