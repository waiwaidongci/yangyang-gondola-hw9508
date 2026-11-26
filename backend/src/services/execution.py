import json
import logging

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from src.config.database import Session
from src.constants.workflow import RunStatus
from src.domain.project import analyze
from src.domain.reports import forecast_ledger
from src.models.dataset import Dataset
from src.models.run import Run
from src.services import issuances
from src.services.audit import record


def recover_jobs():
    with Session.begin() as session:
        session.execute(update(Run).where(Run.status == RunStatus.RUNNING).values(status=RunStatus.QUEUED))


def claim():
    with Session.begin() as session:
        run = session.scalar(select(Run).where(Run.status == RunStatus.QUEUED)
                             .order_by(Run.id).limit(1).with_for_update(skip_locked=True))
        if run is None:
            return None
        run.status = RunStatus.RUNNING
        dataset = session.get(Dataset, run.dataset_id)
        record(session, 'run.started', run.id)
        return run.id, dataset.rows, run.settings, run.created_at


def _build_once(run_id: int, rows: list[dict], settings: dict) -> dict:
    with Session.begin() as session:
        # 先把后来到达的首条实测对回到此前签发的预测上。
        issuances.score_pending(session)
        # 待签的单只允许使用签发时已经对上实测的预测对来选模型。
        pairs = issuances.recent_scored_pairs(session)
        result = analyze(rows, settings, scored_pairs=pairs)
        run = session.get(Run, run_id)
        handover_table = next(table for table in result['tables']
                              if table['key'] == 'staging_handover')
        issuances.register_issuance(session, run, rows, handover_table)
        result['tables'].append(forecast_ledger(issuances.ledger_rows(session)))
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        return result


def execute(job):
    run_id, rows, settings, _issued_at = job
    result = None
    error_message = None
    try:
        try:
            result = _build_once(run_id, rows, settings)
        except IntegrityError:
            # 同起点并发签发时，唯一计分约束可能抢先；重试后本运行按重跑留底。
            logging.getLogger(__name__).warning('运行 %s 触发签发唯一约束，按重跑重试。', run_id)
            result = _build_once(run_id, rows, settings)
    except ValueError as error:
        result = None
        error_message = str(error)
    except Exception:
        logging.getLogger(__name__).exception('计算运行 %s 失败', run_id)
        result = None
        error_message = '计算遇到内部错误，请检查台账后重试。'
    with Session.begin() as session:
        run = session.get(Run, run_id)
        run.status = RunStatus.FAILED if error_message is not None else RunStatus.COMPLETED
        run.result = result
        run.error = error_message
        record(session, 'run.' + run.status, run.id)
