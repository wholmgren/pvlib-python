.. _introduction-to-contributing:

Introduction to contributing
============================

Encouraging more people to help develop pvlib-python is essential to our
success. Therefore, we want to make it easy and rewarding for you to
contribute.

There is a lot of material in this section, aimed at a variety of
contributors from novice to expert. Don't worry if you don't (yet)
understand parts of it.


.. _core-guidelines:

Core guidelines
~~~~~~~~~~~~~~~
While we welcome new contributors, reviewer capacity is limited. Therefore,
following these core guidelines is essential:

* Pull requests (PRs) should address one or more open issues. Context should
  be provided, e.g. a link to the relevant discussion.
* If you are a new contributor, we only accept PRs for issues that a
  maintainer has assigned to you. Other PRs are closed automatically. See
  :ref:`getting-assigned`.
* GSoC: For Google Summer of Code, we invite applications only from those with
  PV modeling experience and who are motivated to join the pvlib maintenance
  team.
* pvlib-python is an advanced scientific modeling toolbox. A background
  in solar energy and/or experience in pvlib-python is required to
  address some issues effectively. It is not always clear which issues
  fall into this bucket. Don't be offended if maintainers close your PR for
  this reason.
* Maintainers reserve the right to close PRs that do not comply with the
  contributing guidelines.


.. _reporting-issues:

Reporting issues
~~~~~~~~~~~~~~~~
Report one problem at a time, and tell us in your own words how you use pvlib
and how the problem affects you. It's fine to use AI to find or diagnose the
problem.

Only report bugs that matter for PV modeling. Use realistic inputs in your
example, and tell us which calculation fails or gives a wrong result, and how
big the error is. Night, missing data and zero irradiance are realistic. Daily
time steps in a cloud smoothing model are not. A mistake that users could
easily make also counts if pvlib gives a wrong result without an error, such as
running a different model when the model name is misspelled. We close reports
about inputs that nobody would use.

Unless you are an established contributor, we only take reports from people who
use pvlib or have a background in solar energy. We close others even if the
problem is real, because we don't have time to review them.


.. _getting-assigned:

Getting an issue assigned to you
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comment on the issue, or :ref:`open a new one <reporting-issues>`, and tell us
in your own words:

* How do you use pvlib, or what is your background in solar energy?
* How does this problem affect you, or why do you need this feature?

We may not reply to requests that leave these out. A thumbs down from a
maintainer means no.

We assign issues to people who use pvlib or have a background in solar energy.
Reporting a valid bug is not enough. If a maintainer assigns the issue to you,
include ``Closes #`` and the issue number in the PR description so that GitHub
links the two. If your PR was closed before the issue was assigned to you, ask
a maintainer to reopen it or open a new one.

Once you have a few merged PRs, you no longer need to be assigned.


.. _guidance-for-using-ai:

Guidance for using AI
~~~~~~~~~~~~~~~~~~~~~
You can use AI however you like in your own copy of pvlib. If you are using AI
for something you send to us, these rules are mandatory:

* Read :ref:`reporting-issues` before you report a problem that AI found.
* Unless you are a maintainer, don't open a PR until a maintainer has assigned
  the issue to you or, if you are an established contributor, invited a PR. We
  will close other PRs.
* State the AI tool and exact model version you used in every issue and PR.
* Write comments and answer questions in your own words, so that people know
  they are talking to a person. If you post text that AI wrote, put it in a
  note box. You don't need the box if AI only translated your text or fixed
  the grammar.

  .. code-block:: none

     > [!NOTE]
     > Written by <tool> (<exact model version>).
     >
     > The AI's text goes here.

* Your PR must include the checklist.
* You must edit your PR comments. We will close PRs that use multiple
  paragraphs to explain what you are doing. You didn't take time to edit,
  maintainers won't take time to read it.

Instructions for AI coding agents are in
`AGENTS.md <https://github.com/pvlib/pvlib-python/blob/main/AGENTS.md>`_.


.. _blocking-accounts:

Blocking accounts
~~~~~~~~~~~~~~~~~
We may block accounts that ignore the rules on this page, post comments that no
person has reviewed, or post comments that add nothing to the discussion.


.. _easy-ways-to-contribute:

Easy ways to contribute
~~~~~~~~~~~~~~~~~~~~~~~

Here are a few ideas for how you can contribute, even if you are new to
pvlib-python, git, or Python:

* Ask and answer `pvlib questions on StackOverflow <http://stackoverflow.com/questions/tagged/pvlib>`_
  and participate in discussions in the `pvlib-python google group <https://groups.google.com/forum/#!forum/pvlib-python>`_.
* Report problems that you run into. See :ref:`reporting-issues`.
* Read issues and pull requests that other people created and
  contribute to the conversation about how to resolve them.
  Look for issues tagged with
  `easy <https://github.com/pvlib/pvlib-python/labels/easy>`_
  or `help wanted <https://github.com/pvlib/pvlib-python/labels/help%20wanted>`_.
* Improve the documentation and the unit tests. See :ref:`getting-assigned`
  first.
* Improve the Example Gallery or add new examples that
  demonstrate how to use pvlib-python in your area of expertise.
* Tell your friends and colleagues about pvlib-python.
* Add your project to our
  `Projects and publications that use pvlib-python wiki
  <https://github.com/pvlib/pvlib-python/wiki/Projects-and-publications-
  that-use-pvlib-python>`_.


This documentation
~~~~~~~~~~~~~~~~~~

If this documentation is unclear, help us improve it! Consider looking
at the `pandas
documentation <http://pandas.pydata.org/pandas-docs/stable/
contributing.html>`_ for inspiration.


Code of Conduct
~~~~~~~~~~~~~~~
All contributors are expected to adhere to the `Contributor Code of Conduct
<https://github.com/pvlib/pvlib-python/blob/main/CODE_OF_CONDUCT.md#contributor-covenant-code-of-conduct>`_.
