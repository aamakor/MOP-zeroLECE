"""Train PPE solutions and record their objectives on one validation split."""

import csv
import json
from func import *
from model import *

LOSS_NAMES = ["TV", "SPA", "COL", "EXP", "CONT", "DET"]


def append_row(path, row):
    with Path(path).open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def validate(model, valloader, loss_names=LOSS_NAMES):
    was_training = model.training
    model.eval()
    running = np.zeros(len(loss_names), dtype=np.float64)
    n_images = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in valloader:
            images, targets = move_batch(batch, device)
            losses, _ = compute_losses(model, images, targets)
            # Weight the final, possibly smaller batch by its image count.
            running += np.asarray([loss.item() for loss in losses]) * len(images)
            n_images += len(images)
    model.train(was_training)
    if n_images == 0:
        raise ValueError("The evaluation loader is empty.")
    values = running / n_images
    return float(values.sum()), values


def runr(initial_epoch, pred_epoch, corr_epoch, optimizer, model, trainloader,
         valloader, hvp_loader, snapshot_dir, img_dir, num_points=5, loss_dir=None,
         preferences=None, initial_checkpoint=None, testloader=None,
         patience=10, min_delta=1e-4, use_patience=True):
    if min(initial_epoch, pred_epoch, corr_epoch, num_points) < 1:
        raise ValueError("Epoch counts and num_points must be positive.")
    if len(trainloader) == 0 or len(valloader) == 0:
        raise ValueError("Training and validation loaders must contain batches.")
    if testloader is not None and len(testloader) == 0:
        raise ValueError("Test loader must contain batches when provided.")
    if preferences is not None:
        preferences = [np.asarray(preference, dtype=float) for preference in preferences]
        if len(preferences) == 0:
            raise ValueError("preferences must contain at least one vector when specified.")
        if any(preference.shape != (len(LOSS_NAMES),) for preference in preferences):
            raise ValueError(f"Each preference must contain {len(LOSS_NAMES)} values.")
        num_points = len(preferences) + 1
    if initial_checkpoint is not None:
        initial_checkpoint = Path(initial_checkpoint).expanduser().resolve()
        if not initial_checkpoint.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {initial_checkpoint}")
    snapshot_dir = Path(snapshot_dir).resolve()
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    loss_dir = Path(loss_dir) if loss_dir else snapshot_dir.parent / "loss_logs"
    loss_dir.mkdir(parents=True, exist_ok=True)
    # Each invocation starts a new set of logs; use separate folders for separate runs.
    epoch_csv = loss_dir / "epoch_losses.csv"
    solution_csv = loss_dir / "solutions.csv"
    epoch_csv.write_text("")
    solution_csv.write_text("")
    device = next(model.parameters()).device

    def record_epoch(stage, branch, epoch, train_losses, val_losses, pref=None, test_losses=None):
        row = {"stage": stage, "branch": branch, "epoch": epoch + 1,
               "preference": json.dumps(pref.tolist()) if pref is not None else ""}
        for split, values in [("train", train_losses), ("val", val_losses)] + (
            [("test", test_losses)] if test_losses is not None else []):
            row[f"{split}_total"] = float(np.sum(values))
            row.update({f"{split}_{name}": float(value)
                        for name, value in zip(LOSS_NAMES, values)})
        append_row(epoch_csv, row)
        print(f"{stage} {branch} | Epoch {epoch + 1} | " +
              " | ".join(f"{name}:{value:.6f}" for name, value in zip(LOSS_NAMES, val_losses)))

    def record_solution(index, checkpoint, selected_from, pref=None, test_losses=None):
        # Re-evaluate the actual saved weights, including any predictor fallback.
        total, values = validate(model, valloader)
        row = {"solution": f"P{index}", "checkpoint": str(checkpoint),
               "selected_from": selected_from, "split": "validation",
               "n_images": len(valloader.dataset),
               "preference": json.dumps(pref.tolist()) if pref is not None else "",
               "total": total}
        row.update({f"loss_{name}": float(value) for name, value in zip(LOSS_NAMES, values)})
        if test_losses is not None:
            test_total, test_values = test_losses
            row["test_total"] = float(test_total)
            row.update({f"test_loss_{name}": float(value)
                        for name, value in zip(LOSS_NAMES, test_values)})
        append_row(solution_csv, row)
        return total, values

    def corrector_qualifies(candidate, predictor, anchor, pref):
        """Keep selected gains and add improvement beyond the predictor."""
        candidate = np.asarray(candidate)
        predictor = np.asarray(predictor)
        anchor = np.asarray(anchor)
        selected = np.asarray(pref) < 0
        other = ~selected
        selected_preserved = bool(
            selected.any()
            and np.all(candidate[selected] <= anchor[selected])
            and np.any(candidate[selected] < anchor[selected])
        )
        improves_other = bool(other.any() and np.any(candidate[other] < predictor[other]))
        improves_all = bool(
            np.all(candidate <= predictor) and np.any(candidate < predictor))
        return selected_preserved and (improves_other or improves_all)

    model.train()
    start = time.time()
    best_val = float("inf")
    patience_counter = 0
    if initial_checkpoint is None:
        for epoch in range(initial_epoch):
            running = np.zeros(len(LOSS_NAMES))
            n_images = 0
            for batch in trainloader:
                images, targets = move_batch(batch, device)
                out = mgda_step(model, images, optimizer, targets)
                running += np.asarray(out["losses"]) * len(images)
                n_images += len(images)
            val_total, val_losses = validate(model, valloader)
            test_losses = None if testloader is None else validate(model, testloader)
            record_epoch("init", -1, epoch, running / n_images, val_losses,
                         test_losses=test_losses[1] if test_losses is not None else None)
            if val_total < best_val - min_delta:
                best_val = val_total
                patience_counter = 0
                torch.save(model.state_dict(), snapshot_dir / "best_model.pth")
            else:
                patience_counter += 1
            if use_patience and patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                model.load_state_dict(torch.load(snapshot_dir / "best_model.pth", map_location=device))
                break

        init_checkpoint = snapshot_dir / f"init_{epoch}.pth"
        torch.save(model.state_dict(), init_checkpoint)
    else:
        model.load_state_dict(torch.load(initial_checkpoint, map_location=device))
        init_checkpoint = initial_checkpoint
        val_total, val_losses = validate(model, valloader)
        print(f"Loaded initial checkpoint: {initial_checkpoint}")
        print("Initial validation losses: " +
              " | ".join(f"{name}:{value:.6f}"
                         for name, value in zip(LOSS_NAMES, val_losses)))

    test_losses = None if testloader is None else validate(model, testloader)
    val_total, val_losses = record_solution(0, init_checkpoint, "init", test_losses=test_losses)
    saved_solutions = 1
    if test_losses is not None:
        print("Initial test losses: " +
              " | ".join(f"{name}:{value:.6f}"
                         for name, value in zip(LOSS_NAMES, test_losses[1])))
    print("Total initial training time:", time.time() - start)

    for count in range(num_points - 1):
        # Retry this branch only after predictor, backtracking, and corrector all fail.
        while True:
            pref = (preferences[count] if preferences is not None
                    else np.asarray(get_preference(len(LOSS_NAMES))))
            predictor_qualified = False
            for use_backtrack in (False, True):
                # Retry from the fixed initial anchor, never from a failed predictor.
                # The next preference starts this loop again with backtracking off.
                model.load_state_dict(torch.load(init_checkpoint, map_location=device))
                optimizer.state.clear()
                model.train()
                jacobian_trainiter = iter(trainloader)
                jacobians_buffer_tensor = compute_grads(
                    model, trainloader, jacobian_trainiter)
                jacobians_buffer = jacobians_buffer_tensor.detach().cpu().numpy()
                alpha_buffer = compute_alpha(jacobians_buffer_tensor)
                stage = "pred_backtrack" if use_backtrack else "pred"

                for pred in range(pred_epoch):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    res, prev, alpha = predictor_step(
                        model, pref, count,
                        linear_op_template=HVPLinearOperator(hvp_loader, model),
                        trainloader=trainloader, jacobians_buffer=jacobians_buffer,
                        alpha_buffer=alpha_buffer, jacobian_trainiter=jacobian_trainiter,
                        prev_v=None, step_size=0.1, n_obj=len(LOSS_NAMES), maxiter=50,
                        momentum=0.9, printed_corner=pred > 0,
                        printed_extreme=pred > 0,
                        printed_direction_impossible=pred > 0,
                        printed_step=pred > 0, backtrack=use_backtrack)
                    # Evaluate even when no predictor move was accepted.
                    _, train_losses = validate(model, trainloader)
                    pval_total, pval_losses = validate(model, valloader)
                    predictor_losses = pval_losses.copy()
                    ptest_losses = None if testloader is None else validate(model, testloader)
                    record_epoch(stage, count, pred, train_losses, pval_losses, pref,
                                 test_losses=ptest_losses[1]
                                 if ptest_losses is not None else None)
                    suffix = "_bt" if use_backtrack else ""
                    pred_checkpoint = snapshot_dir / f"pred_{count}_{pred}{suffix}.pth"
                    torch.save(model.state_dict(), pred_checkpoint)
                    if minimizes_selected(pval_losses, val_losses, pref):
                        predictor_qualified = True
                        print("Predictor stopping: desired objectives have been minimized"
                              + (" with backtracking" if use_backtrack else ""))
                        torch.save(model.state_dict(), snapshot_dir / "best_modelp.pth")
                        break

                if predictor_qualified:
                    break
                if not use_backtrack:
                    print("Predictor did not minimize the selected objectives; "
                          "retrying from the initial anchor with backtracking enabled.")

            if not predictor_qualified:
                print(f"Predictor for branch {count} did not jointly minimize all "
                      "selected objectives; running the corrector before deciding.")

            for corr in range(corr_epoch):
                model.train()
                running = np.zeros(len(LOSS_NAMES))
                n_images = 0
                for batch in trainloader:
                    images, targets = move_batch(batch, device)
                    out = mgda_step(model, images, optimizer, targets)
                    running += np.asarray(out["losses"]) * len(images)
                    n_images += len(images)
                cval_total, cval_losses = validate(model, valloader)
                ctest_losses = None if testloader is None else validate(model, testloader)
                record_epoch("corr", count, corr, running / n_images, cval_losses, pref,
                             test_losses=ctest_losses[1] if ctest_losses is not None else None)
                if corrector_qualifies(
                        cval_losses, predictor_losses, val_losses, pref):
                    print("Corrector stopping: selected improvements were preserved and "
                          "the predictor was improved on other objectives")
                    break

            corrector_qualified = corrector_qualifies(
                cval_losses, predictor_losses, val_losses, pref)
            if corrector_qualified:
                selected_from = "corr"
                torch.save(model.state_dict(), snapshot_dir / "best_modelc.pth")
            elif predictor_qualified:
                print("Corrector did not preserve the selected improvements and improve "
                      "beyond the predictor; reverting to the qualified predictor.")
                model.load_state_dict(torch.load(pred_checkpoint, map_location=device))
                selected_from = "pred"
            else:
                print(f"Rejecting preference for branch {count}: neither the predictor "
                      "nor corrector qualified against the initial anchor.")
                replacement = np.asarray(get_preference(len(LOSS_NAMES)), dtype=float)
                replacement[-1] = -1.0
                if preferences is not None:
                    preferences[count] = replacement
                print(f"Retrying branch {count} with replacement preference {replacement}.")
                continue
            checkpoint = snapshot_dir / f"corr_{count}_{corr}.pth"
            torch.save(model.state_dict(), checkpoint)
            ctest_losses = None if testloader is None else validate(model, testloader)
            cval_total, cval_losses = record_solution(
                count + 1, checkpoint, selected_from, pref, test_losses=ctest_losses)
            saved_solutions += 1
            break

    print(f"Saved {saved_solutions} qualified solution vectors to {solution_csv}")
