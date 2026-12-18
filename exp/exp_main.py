from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, PatchTST, SparseTSF
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
from utils.distdf_fft_ot import cal_wasserstein

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'Linear': Linear,
            'PatchTST': PatchTST,
            'SparseTSF': SparseTSF
        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.loss == "mae":
            criterion = nn.L1Loss()
        elif self.args.loss == "mse":
            criterion = nn.MSELoss()
        elif self.args.loss == "smooth":
            criterion = nn.SmoothL1Loss()
        else:
            criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        # Trainings-, Validierungs- und Testdaten laden
        # Die DataLoader liefern später die Daten batchweise an das Modell
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        # Pfad für Checkpoints erstellen
        # Dort wird später das beste Modell gespeichert
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        # Startzeit merken
        # Wird später genutzt, um Trainingsgeschwindigkeit und Restzeit zu berechnen
        time_now = time.time()

        # Anzahl der Trainingsschritte pro Epoche
        # Ein Schritt entspricht einem Batch
        train_steps = len(train_loader)

        # Early Stopping vorbereiten
        # Wenn sich der Validierungs-Loss mehrere Epochen nicht verbessert, wird das Training beendet.
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        # Optimizer auswählen
        # Der Optimizer verändert später die Modellparameter
        model_optim = self._select_optimizer()

        # Loss-Funktion auswählen
        # hier = normale MSE-Loss
        criterion = self._select_criterion()

        # nicht relevant, da use_amp = False
        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        # Scheduler für die Learning Rate
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start,
                                            epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        # Äußere Trainingsschleife
        # Jede vollständige Runde über die Trainingsdaten ist eine Epoche
        for epoch in range(self.args.train_epochs):
            iter_count = 0 
            train_loss = [] # Loss-Werte der einzelnen Batches sammeln
            self.model.train() # Modell in den Trainingsmodus setzen
            epoch_time = time.time() # Startzeit der aktuellen Epoche speichern
            
            # Trainingsdaten Batch für Batch durchlaufen
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad() # Gradienten aus dem vorherigen Trainingsschritt zurücksetzen
                batch_x = batch_x.float().to(self.device) # batch_x enthält die Eingabedaten bzw. die vergangenen Zeitpunkte
                batch_y = batch_y.float().to(self.device) # batch_y enthält die Zielwerte bzw. die echte Zukunft
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input 
                # nicht verwendet
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
#--------------------------------------------------------------------------------------------
# MODELLVORHERSAGE
#--------------------------------------------------------------------------------------------
                # encoder - decoder
                # if-Teil überspringen (use_amp = False)
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                # verwendet (use_amp = False)
                else:
                    # prüfen welche Forecasting-Modell verwendet wird
                    # model = SparseTSF
                    if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                        # SparseTSF benötigt nur batch_x als Eingabe
                        # aus der Vergangenheit eine Vorhersage erzeugen
                        outputs = self.model(batch_x)
                    
                    # else-Teil überspringen
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)

                    # kann bei Bedarf verwendet werden
                    # Feature auswahl
                    f_dim = -1 if self.args.features == 'MS' else 0 # hier f_dim = 0
                    # Vorhersage auf den gewünschten Forecast-Horizont begrenzen , pred_Len setzen
                    outputs = outputs[:, -self.args.pred_len:, f_dim:] 
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

#--------------------------------------------------------------------------------------
# URSPRÜNGLICHER SPARSETSF-LOSS 
#--------------------------------------------------------------------------------------                  
                    #loss = criterion(outputs, batch_y) # criterion = MSE

#--------------------------------------------------------------------------------------
# TODO INTEGRATION Der DISTDF-LOSS
                    # Normaler SparseTSF-Forecasting-Loss aka MSE
                    loss_rec = criterion(outputs, batch_y)

                    # DistDF: Vergangenheit + vorhergesagte Zukunft
                    joint_pred = torch.cat((batch_x, outputs), dim=1)

                    # DistDF: Vergangenheit + echte Zukunft
                    joint_true = torch.cat((batch_x, batch_y), dim=1)

                    # Zusätzlichen DistDF-/Wasserstein-Loss berechnen
                    loss_auxi = cal_wasserstein(
                        joint_pred,
                        joint_true,
                        distance="wasserstein_empirical_per_dim",
                        ot_type="upper_bound",
                        var_weight=0.002,
                        mean_weight=1.0
                    )

                    # MSE und DistDF kombinieren
                    rec_lambda = 0.9
                    auxi_lambda = 0.1

                    loss = rec_lambda * loss_rec + auxi_lambda * loss_auxi
                    # einzelne Loss-Werte ausgeben -> ersten Batch jeder Epoche
                    if i == 0:
                        print(
                            f"MSE-Loss: {loss_rec.item():.6f} | "
                            f"DistDF-Loss: {loss_auxi.item():.6f} | "
                            f"Gesamt-Loss: {loss.item():.6f}"
                        )
#--------------------------------------------------------------------------------------
                    
                    #aktuellen loss dieses Batches speichern
                    train_loss.append(loss.item())

#--------------------------------------------------------------------------------------
# AUSGABE WÄHREND DES TRAININGS
#--------------------------------------------------------------------------------------          
                # alle 100 Iterationen der aktuelle Loss ausgeben
                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

#--------------------------------------------------------------------------------------
# BACKPROPAGATION
#--------------------------------------------------------------------------------------
                # if-Teil überpspringen (use_amp = False)
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()

                # else-Teil verwendet (use_amp = False)
                else:
                    loss.backward()
                    model_optim.step() # aktualisiert die Params von SparseTSF

                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

# Ende einer Epoche

            #Dauer der Epoche ausgeben
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            # Durchschnittlichen Trainings-Loss aus allen Batches berechnen
            train_loss = np.average(train_loss)
            # Validierungs-Loss berechnen
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            # Test-Loss berechnen
            test_loss = self.vali(test_data, test_loader, criterion)

            # Ergebnisse der Epoche ausgeben
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))

#---------------------------------------------------------------------------------------------
# EARLY STOPPING
#---------------------------------------------------------------------------------------------

            # Validierungs-Loss überprüfen
            # Bei einer Verbesserung wird das Modell gespeichert
            early_stopping(vali_loss, self.model, path)
            # Nur wenn über mehrere Epochen keine Verbesserung stattgefunden hat
            if early_stopping.early_stop:
                print("Early stopping")
                break

# --------------------------------------------------------------------------------------------
# LEARNING RATE NACH DER EPOCHE
#---------------------------------------------------------------------------------------------
            # wenn lradj != TST learning Rate anpassen
            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            # else-Teil nur bei lradj = TST 
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        # Pfad zum gespeicherten besten Modell
        best_model_path = path + '/' + 'checkpoint.pth'
        #self.model.load_state_dict(torch.load(best_model_path, map_location="cuda:0"))
        #NB hat keinen CUDA-GPU
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))


        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            #self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location="cuda:0"))
            #NB hat keinen CUDA-GPU
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                # print(outputs.shape,batch_y.shape)
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs  # outputs.detach().cpu().numpy()  # .squeeze()
                true = batch_y  # batch_y.detach().cpu().numpy()  # .squeeze()

                preds.append(pred)
                trues.append(true)
                # inputx.append(batch_x.detach().cpu().numpy())
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            test_params_flop(self.model, (batch_x.shape[1],batch_x.shape[2]))
            # test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            exit()

        # fix bug
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        # inputx = np.concatenate(inputx, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        # inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe,rse, corr]))
        # np.save(folder_path + 'pred.npy', preds)
        # np.save(folder_path + 'true.npy', trues)
        # np.save(folder_path + 'x.npy', inputx)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(
                    batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'Linear', 'TST', 'SparseTSF'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()  # .squeeze()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
